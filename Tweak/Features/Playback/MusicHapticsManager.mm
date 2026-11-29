#import "MusicHapticsManager.h"
#import "../../Runtime/Preferences.h"
#import "../Downloads/DownloadLog.h"

#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreHaptics/CoreHaptics.h>
#import <UIKit/UIKit.h>

#import <atomic>
#import <math.h>
#import <stdint.h>
#import <string.h>
#import <time.h>

namespace {

constexpr uint64_t kDispatchThrottleNs = 20000000ULL;    // 50 Hz (within 30-60 Hz)
constexpr uint64_t kKickCooldownNs = 110000000ULL;       // ~9 Hz max transient pulse rate
constexpr uint64_t kSilenceGateDelayNs = 220000000ULL;   // 220 ms until continuous output mutes
constexpr uint64_t kIdleShutdownDelayNs = 3000000000ULL; // 3.0 s until CHHapticEngine stops
constexpr uint64_t kRestartBackoffNs = 500000000ULL;     // 500 ms retry backoff on engine error
constexpr UInt32 kDSPChunkFrames = 256;
constexpr double kContinuousPatternDuration = 60.0;

static inline uint64_t YTKACEMonotonicNowNs(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline float YTKACEClampFloat(float value, float minValue, float maxValue) {
    if (!isfinite(value)) return minValue;
    if (value < minValue) return minValue;
    if (value > maxValue) return maxValue;
    return value;
}

static inline double YTKACEFlushDenormal(double value) {
    if (!isfinite(value) || fabs(value) < 1e-24) return 0.0;
    return value;
}

// Configuration & lifecycle atomics read on the real-time audio thread.
std::atomic<bool> gActiveProcessing{false};
std::atomic<float> gIntensityScale{1.0f};
std::atomic<double> gCutoffHz{120.0};
std::atomic<bool> gKickBoostEnabled{true};
std::atomic<double> gFallbackSampleRate{48000.0};
std::atomic<bool> gNeedsDSPReset{false};

// DSP -> CoreHaptics queue lock-free handoff atomics.
std::atomic<float> gTargetIntensity{0.0f};
std::atomic<float> gTargetSharpness{0.25f};
std::atomic<float> gPendingKickIntensity{0.0f};
std::atomic<float> gPendingKickSharpness{0.65f};
std::atomic<uint64_t> gLastAudioTimeNs{0};
std::atomic<uint64_t> gLastDispatchTimeNs{0};
std::atomic<void *> gSignalSourcePtr{nullptr};

// Non-blocking guard ensuring only one audio callback updates DSP state at a time.
std::atomic_flag gDSPBusy = ATOMIC_FLAG_INIT;

struct YTKACEDSPGuard {
    bool acquired;
    YTKACEDSPGuard() : acquired(!gDSPBusy.test_and_set(std::memory_order_acquire)) {}
    ~YTKACEDSPGuard() {
        if (acquired) {
            gDSPBusy.clear(std::memory_order_release);
        }
    }
};

struct YTKACEBiquadState {
    double sampleRate = 0.0;
    double cutoffHz = 0.0;
    double coeffs[5] = {1.0, 0.0, 0.0, 0.0, 0.0}; // {b0, b1, b2, a1, a2}
    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;

    float smoothedEnergy = 0.0f;
    float slowBaseline = 0.0f;
    uint64_t lastKickNs = 0;

    void resetHistory() {
        x1 = 0.0;
        x2 = 0.0;
        y1 = 0.0;
        y2 = 0.0;
        smoothedEnergy = 0.0f;
        slowBaseline = 0.0f;
    }

    void updateCoefficientsIfNeeded(double sr, double fc) {
        if (sr < 8000.0 || sr > 192000.0) sr = 48000.0;
        const double nyquist = sr * 0.45;
        if (fc < 30.0) fc = 30.0;
        if (fc > nyquist) fc = nyquist;

        if (fabs(sr - sampleRate) < 1.0 && fabs(fc - cutoffHz) < 0.5) {
            return;
        }

        // Second-order Butterworth low-pass biquad (Q = 1 / sqrt(2)).
        const double omega = 2.0 * M_PI * fc / sr;
        const double sinW = sin(omega);
        const double cosW = cos(omega);
        const double q = 0.70710678118654752440;
        const double alpha = sinW / (2.0 * q);
        const double a0 = 1.0 + alpha;

        coeffs[0] = ((1.0 - cosW) * 0.5) / a0; // b0
        coeffs[1] = (1.0 - cosW) / a0;         // b1
        coeffs[2] = ((1.0 - cosW) * 0.5) / a0; // b2
        coeffs[3] = (-2.0 * cosW) / a0;        // a1
        coeffs[4] = (1.0 - alpha) / a0;        // a2

        sampleRate = sr;
        cutoffHz = fc;
        x1 = 0.0;
        x2 = 0.0;
        y1 = 0.0;
        y2 = 0.0;
    }
};

YTKACEBiquadState gDSPState;

static inline void YTKACEAtomicMaxFloat(std::atomic<float> &target, float candidate) {
    float current = target.load(std::memory_order_relaxed);
    while (candidate > current &&
           !target.compare_exchange_weak(current, candidate,
                                         std::memory_order_release,
                                         std::memory_order_relaxed)) {
    }
}

static bool YTKACEExtractMonoChunk(const AudioBufferList *bufferList,
                                   UInt32 startFrame,
                                   UInt32 chunkFrames,
                                   const AudioStreamBasicDescription &asbd,
                                   float *outMono) {
    if (bufferList == nullptr || bufferList->mNumberBuffers == 0 || chunkFrames == 0) {
        return false;
    }

    const bool isFloat = (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0;
    const bool isNonInterleaved = (asbd.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0;
    const bool isSignedInt = (asbd.mFormatFlags & kAudioFormatFlagIsSignedInteger) != 0;
    const UInt32 bits = asbd.mBitsPerChannel != 0 ? asbd.mBitsPerChannel : (isFloat ? 32 : 16);

    if (isFloat && bits == 32) {
        if (isNonInterleaved || bufferList->mNumberBuffers > 1) {
            const AudioBuffer &buf0 = bufferList->mBuffers[0];
            if (buf0.mData == nullptr ||
                buf0.mDataByteSize < (startFrame + chunkFrames) * sizeof(float)) {
                return false;
            }
            const float *ch0 = static_cast<const float *>(buf0.mData) + startFrame;
            if (bufferList->mNumberBuffers >= 2) {
                const AudioBuffer &buf1 = bufferList->mBuffers[1];
                if (buf1.mData != nullptr &&
                    buf1.mDataByteSize >= (startFrame + chunkFrames) * sizeof(float)) {
                    const float *ch1 = static_cast<const float *>(buf1.mData) + startFrame;
                    vDSP_vadd(ch0, 1, ch1, 1, outMono, 1, chunkFrames);
                    const float half = 0.5f;
                    vDSP_vsmul(outMono, 1, &half, outMono, 1, chunkFrames);
                    return true;
                }
            }
            memcpy(outMono, ch0, chunkFrames * sizeof(float));
            return true;
        }

        // Interleaved Float32
        const AudioBuffer &buf = bufferList->mBuffers[0];
        const UInt32 channels = asbd.mChannelsPerFrame > 0
            ? asbd.mChannelsPerFrame
            : (buf.mNumberChannels > 0 ? buf.mNumberChannels : 1);
        if (buf.mData == nullptr ||
            buf.mDataByteSize < (startFrame + chunkFrames) * channels * sizeof(float)) {
            return false;
        }
        const float *src = static_cast<const float *>(buf.mData) + (startFrame * channels);
        if (channels == 1) {
            memcpy(outMono, src, chunkFrames * sizeof(float));
        } else {
            const float invCh = 1.0f / static_cast<float>(channels);
            for (UInt32 i = 0; i < chunkFrames; ++i) {
                float sum = 0.0f;
                const UInt32 base = i * channels;
                for (UInt32 c = 0; c < channels; ++c) {
                    sum += src[base + c];
                }
                outMono[i] = sum * invCh;
            }
        }
        return true;
    }

    if (isSignedInt && bits == 16) {
        constexpr float kInt16Scale = 1.0f / 32768.0f;
        if (isNonInterleaved || bufferList->mNumberBuffers > 1) {
            const AudioBuffer &buf0 = bufferList->mBuffers[0];
            if (buf0.mData == nullptr ||
                buf0.mDataByteSize < (startFrame + chunkFrames) * sizeof(int16_t)) {
                return false;
            }
            const int16_t *ch0 = static_cast<const int16_t *>(buf0.mData) + startFrame;
            if (bufferList->mNumberBuffers >= 2 &&
                bufferList->mBuffers[1].mData != nullptr &&
                bufferList->mBuffers[1].mDataByteSize >= (startFrame + chunkFrames) * sizeof(int16_t)) {
                const int16_t *ch1 = static_cast<const int16_t *>(bufferList->mBuffers[1].mData) + startFrame;
                for (UInt32 i = 0; i < chunkFrames; ++i) {
                    outMono[i] = (static_cast<float>(ch0[i]) + static_cast<float>(ch1[i])) * (0.5f * kInt16Scale);
                }
            } else {
                for (UInt32 i = 0; i < chunkFrames; ++i) {
                    outMono[i] = static_cast<float>(ch0[i]) * kInt16Scale;
                }
            }
            return true;
        }

        const AudioBuffer &buf = bufferList->mBuffers[0];
        const UInt32 channels = asbd.mChannelsPerFrame > 0
            ? asbd.mChannelsPerFrame
            : (buf.mNumberChannels > 0 ? buf.mNumberChannels : 1);
        if (buf.mData == nullptr ||
            buf.mDataByteSize < (startFrame + chunkFrames) * channels * sizeof(int16_t)) {
            return false;
        }
        const int16_t *src = static_cast<const int16_t *>(buf.mData) + (startFrame * channels);
        const float scale = kInt16Scale / static_cast<float>(channels);
        for (UInt32 i = 0; i < chunkFrames; ++i) {
            float sum = 0.0f;
            const UInt32 base = i * channels;
            for (UInt32 c = 0; c < channels; ++c) {
                sum += static_cast<float>(src[base + c]);
            }
            outMono[i] = sum * scale;
        }
        return true;
    }

    if (isSignedInt && bits == 32) {
        const UInt32 fracBits =
            (asbd.mFormatFlags & kLinearPCMFormatFlagsSampleFractionMask) >>
            kLinearPCMFormatFlagsSampleFractionShift;
        const float int32Scale = fracBits > 0 && fracBits < 31
            ? (1.0f / static_cast<float>(1u << fracBits))
            : (1.0f / 2147483648.0f);
        if (isNonInterleaved || bufferList->mNumberBuffers > 1) {
            const AudioBuffer &buf0 = bufferList->mBuffers[0];
            if (buf0.mData == nullptr ||
                buf0.mDataByteSize < (startFrame + chunkFrames) * sizeof(int32_t)) {
                return false;
            }
            const int32_t *ch0 = static_cast<const int32_t *>(buf0.mData) + startFrame;
            if (bufferList->mNumberBuffers >= 2 &&
                bufferList->mBuffers[1].mData != nullptr &&
                bufferList->mBuffers[1].mDataByteSize >= (startFrame + chunkFrames) * sizeof(int32_t)) {
                const int32_t *ch1 = static_cast<const int32_t *>(bufferList->mBuffers[1].mData) + startFrame;
                for (UInt32 i = 0; i < chunkFrames; ++i) {
                    outMono[i] = (static_cast<float>(ch0[i]) + static_cast<float>(ch1[i])) * (0.5f * int32Scale);
                }
            } else {
                for (UInt32 i = 0; i < chunkFrames; ++i) {
                    outMono[i] = static_cast<float>(ch0[i]) * int32Scale;
                }
            }
            return true;
        }

        const AudioBuffer &buf = bufferList->mBuffers[0];
        const UInt32 channels = asbd.mChannelsPerFrame > 0
            ? asbd.mChannelsPerFrame
            : (buf.mNumberChannels > 0 ? buf.mNumberChannels : 1);
        if (buf.mData == nullptr ||
            buf.mDataByteSize < (startFrame + chunkFrames) * channels * sizeof(int32_t)) {
            return false;
        }
        const int32_t *src = static_cast<const int32_t *>(buf.mData) + (startFrame * channels);
        const float scale = int32Scale / static_cast<float>(channels);
        for (UInt32 i = 0; i < chunkFrames; ++i) {
            float sum = 0.0f;
            const UInt32 base = i * channels;
            for (UInt32 c = 0; c < channels; ++c) {
                sum += static_cast<float>(src[base + c]);
            }
            outMono[i] = sum * scale;
        }
        return true;
    }

    return false;
}

} // namespace

BOOL YTKACEMusicHapticsShouldProcessAudio(void) {
    return gActiveProcessing.load(std::memory_order_relaxed) ? YES : NO;
}

void YTKACEMusicHapticsProcessAudioBuffer(const AudioBufferList *bufferList,
                                          UInt32 frameCount,
                                          const AudioStreamBasicDescription *format) {
    if (!gActiveProcessing.load(std::memory_order_relaxed)) {
        return;
    }
    if (bufferList == nullptr || bufferList->mNumberBuffers == 0 || frameCount == 0) {
        return;
    }

    YTKACEDSPGuard guard;
    if (!guard.acquired) {
        return;
    }

    if (gNeedsDSPReset.exchange(false, std::memory_order_relaxed)) {
        gDSPState.resetHistory();
    }

    AudioStreamBasicDescription effectiveFormat;
    if (format != nullptr && format->mSampleRate > 0.0) {
        effectiveFormat = *format;
    } else {
        memset(&effectiveFormat, 0, sizeof(effectiveFormat));
        effectiveFormat.mSampleRate = gFallbackSampleRate.load(std::memory_order_relaxed);
        effectiveFormat.mFormatID = kAudioFormatLinearPCM;
        effectiveFormat.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked |
                                       kAudioFormatFlagIsNonInterleaved;
        effectiveFormat.mBitsPerChannel = 32;
        effectiveFormat.mChannelsPerFrame = bufferList->mNumberBuffers > 1 ? bufferList->mNumberBuffers : 1;
        effectiveFormat.mFramesPerPacket = 1;
        effectiveFormat.mBytesPerFrame = sizeof(float);
        effectiveFormat.mBytesPerPacket = sizeof(float);
    }

    const double cutoffHz = gCutoffHz.load(std::memory_order_relaxed);
    gDSPState.updateCoefficientsIfNeeded(effectiveFormat.mSampleRate, cutoffHz);

    float monoChunk[kDSPChunkFrames];
    double inDouble[kDSPChunkFrames + 2];
    double outDouble[kDSPChunkFrames + 2];

    double totalBassSumSq = 0.0;
    double totalFullSumSq = 0.0;
    UInt32 processedFrames = 0;

    while (processedFrames < frameCount) {
        const UInt32 remaining = frameCount - processedFrames;
        const UInt32 n = remaining < kDSPChunkFrames ? remaining : kDSPChunkFrames;

        if (!YTKACEExtractMonoChunk(bufferList, processedFrames, n, effectiveFormat, monoChunk)) {
            break;
        }

        // Guard against any non-finite samples from upstream decoders.
        for (UInt32 i = 0; i < n; ++i) {
            if (!isfinite(monoChunk[i])) {
                monoChunk[i] = 0.0f;
            }
        }

        float chunkFullSq = 0.0f;
        vDSP_svesq(monoChunk, 1, &chunkFullSq, n);
        totalFullSumSq += static_cast<double>(chunkFullSq);

        inDouble[0] = gDSPState.x2;
        inDouble[1] = gDSPState.x1;
        vDSP_vspdp(monoChunk, 1, inDouble + 2, 1, n);

        outDouble[0] = gDSPState.y2;
        outDouble[1] = gDSPState.y1;

        vDSP_deq22D(inDouble, 1, gDSPState.coeffs, outDouble, 1, n);

        gDSPState.x2 = YTKACEFlushDenormal(inDouble[n]);
        gDSPState.x1 = YTKACEFlushDenormal(inDouble[n + 1]);
        gDSPState.y2 = YTKACEFlushDenormal(outDouble[n]);
        gDSPState.y1 = YTKACEFlushDenormal(outDouble[n + 1]);

        double chunkBassSq = 0.0;
        vDSP_svesqD(outDouble + 2, 1, &chunkBassSq, n);
        totalBassSumSq += chunkBassSq;

        processedFrames += n;
    }

    if (processedFrames == 0) {
        return;
    }

    const float bassRMS = sqrtf(static_cast<float>(totalBassSumSq / static_cast<double>(processedFrames)));
    const float fullRMS = sqrtf(static_cast<float>(totalFullSumSq / static_cast<double>(processedFrames)));
    const float dt = static_cast<float>(processedFrames) / static_cast<float>(gDSPState.sampleRate);

    // Silence/noise-floor gate so pauses and quiet dialogue do not rumble.
    constexpr float kNoiseFloor = 0.008f;
    float targetEnergy = 0.0f;
    if (bassRMS > kNoiseFloor) {
        const float normalized = YTKACEClampFloat((bassRMS - kNoiseFloor) / 0.28f, 0.0f, 1.0f);
        targetEnergy = powf(normalized, 0.72f);
    }

    // Fast attack (~15 ms), musical release (~110 ms) envelope follower.
    const float tau = targetEnergy > gDSPState.smoothedEnergy ? 0.015f : 0.110f;
    const float alpha = 1.0f - expf(-dt / tau);
    gDSPState.smoothedEnergy += alpha * (targetEnergy - gDSPState.smoothedEnergy);
    if (gDSPState.smoothedEnergy < 0.002f) {
        gDSPState.smoothedEnergy = 0.0f;
    }

    // Slow bass baseline (~180 ms) for transient kick/drop detection.
    const float slowAlpha = 1.0f - expf(-dt / 0.180f);
    const float prevBaseline = gDSPState.slowBaseline;
    gDSPState.slowBaseline += slowAlpha * (bassRMS - gDSPState.slowBaseline);

    const float intensityScale = gIntensityScale.load(std::memory_order_relaxed);
    const float scaledIntensity = YTKACEClampFloat(gDSPState.smoothedEnergy * intensityScale, 0.0f, 1.0f);

    // Modulate sharpness: deep sub-bass stays warm/low sharpness; punchy upper-bass/attacks get crisper.
    const float cutoffFactor = YTKACEClampFloat(static_cast<float>((cutoffHz - 80.0) / 170.0), 0.0f, 1.0f);
    const float bassRatio = bassRMS / (fullRMS + 0.0005f);
    const float transientDelta = bassRMS - prevBaseline;
    const float transientBoostSharpness = YTKACEClampFloat(transientDelta * 2.5f, 0.0f, 0.35f);
    const float sharpness = YTKACEClampFloat(
        0.15f + cutoffFactor * 0.22f + (1.0f - YTKACEClampFloat(bassRatio, 0.0f, 1.0f)) * 0.18f +
        transientBoostSharpness,
        0.08f, 0.85f);

    const uint64_t nowNs = YTKACEMonotonicNowNs();
    gLastAudioTimeNs.store(nowNs, std::memory_order_relaxed);
    gTargetIntensity.store(scaledIntensity, std::memory_order_relaxed);
    gTargetSharpness.store(sharpness, std::memory_order_relaxed);

    // Transient kick onset detection with cooldown.
    if (gKickBoostEnabled.load(std::memory_order_relaxed)) {
        const float transientRatio = bassRMS / (prevBaseline + 0.012f);
        if (bassRMS > 0.032f &&
            transientDelta > 0.026f &&
            transientRatio > 1.45f &&
            (nowNs - gDSPState.lastKickNs) >= kKickCooldownNs) {
            gDSPState.lastKickNs = nowNs;
            const float kickIntensity = YTKACEClampFloat(
                (0.28f + transientDelta * 4.2f) * intensityScale, 0.25f, 1.0f);
            const float kickSharpness = YTKACEClampFloat(0.55f + cutoffFactor * 0.25f, 0.50f, 0.88f);
            YTKACEAtomicMaxFloat(gPendingKickIntensity, kickIntensity);
            gPendingKickSharpness.store(kickSharpness, std::memory_order_relaxed);
        }
    }

    // Throttle dispatch to ~50 Hz so CoreHaptics is never flooded.
    const uint64_t lastDispatch = gLastDispatchTimeNs.load(std::memory_order_relaxed);
    if (nowNs >= lastDispatch && (nowNs - lastDispatch) >= kDispatchThrottleNs) {
        gLastDispatchTimeNs.store(nowNs, std::memory_order_relaxed);
        void *rawSource = gSignalSourcePtr.load(std::memory_order_acquire);
        if (rawSource != nullptr) {
            dispatch_source_merge_data((__bridge dispatch_source_t)rawSource, 1);
        }
    }
}

@implementation YTKACEMusicHapticsManager {
    BOOL _supportsHaptics;
    BOOL _enabled;
    BOOL _disableInLowPowerMode;
    BOOL _inBackground;
    BOOL _audioInterrupted;
    BOOL _lowPowerMode;

    dispatch_queue_t _hapticsQueue;
    dispatch_source_t _signalSource;
    dispatch_source_t _idleTimer;
    BOOL _idleTimerArmed;

    CHHapticEngine *_engine;
    id<CHHapticAdvancedPatternPlayer> _continuousPlayer;
    id<CHHapticPatternPlayer> _lastTransientPlayer;
    BOOL _engineRunning;
    BOOL _continuousPlaying;
    float _lastSentIntensity;
    float _lastSentSharpness;
    uint64_t _lastStartFailureNs;
}

+ (instancetype)sharedManager {
    static YTKACEMusicHapticsManager *instance = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        instance = [[self alloc] init];
    });
    return instance;
}

- (instancetype)init {
    self = [super init];
    if (self == nil) return nil;

    if (NSClassFromString(@"CHHapticEngine") != Nil) {
        _supportsHaptics = CHHapticEngine.capabilitiesForHardware.supportsHaptics;
    } else {
        _supportsHaptics = NO;
    }

    _lowPowerMode = NSProcessInfo.processInfo.isLowPowerModeEnabled;
    if (NSThread.isMainThread) {
        _inBackground = UIApplication.sharedApplication.applicationState == UIApplicationStateBackground;
    } else {
        _inBackground = NO;
        __weak YTKACEMusicHapticsManager *weakSelf = self;
        dispatch_async(dispatch_get_main_queue(), ^{
            YTKACEMusicHapticsManager *strongSelf = weakSelf;
            if (strongSelf == nil) return;
            const BOOL inBackground =
                UIApplication.sharedApplication.applicationState == UIApplicationStateBackground;
            dispatch_async(strongSelf->_hapticsQueue, ^{
                strongSelf->_inBackground = inBackground;
                [strongSelf updateActiveStateOnQueue];
            });
        });
    }

    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
        DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
    _hapticsQueue = dispatch_queue_create("com.ytkace.musichaptics", attr);

    if (_supportsHaptics) {
        __weak YTKACEMusicHapticsManager *weakSelf = self;

        _signalSource = dispatch_source_create(DISPATCH_SOURCE_TYPE_DATA_OR, 0, 0, _hapticsQueue);
        dispatch_source_set_event_handler(_signalSource, ^{
            [weakSelf handleAudioSignalOnQueue];
        });
        dispatch_resume(_signalSource);
        gSignalSourcePtr.store((__bridge void *)_signalSource, std::memory_order_release);

        _idleTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, _hapticsQueue);
        dispatch_source_set_timer(_idleTimer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
        dispatch_source_set_event_handler(_idleTimer, ^{
            [weakSelf handleIdleTickOnQueue];
        });
        dispatch_resume(_idleTimer);
    }

    [self registerObservers];
    [self refreshConfiguration];

    YTKACEDownloadLog(@"musichaptics", @"initialized supportsHaptics=%d", _supportsHaptics);
    return self;
}

- (void)dealloc {
    [NSNotificationCenter.defaultCenter removeObserver:self];
    gActiveProcessing.store(false, std::memory_order_release);
    gSignalSourcePtr.store(nullptr, std::memory_order_release);
    if (_signalSource != nil) {
        dispatch_source_cancel(_signalSource);
    }
    if (_idleTimer != nil) {
        dispatch_source_cancel(_idleTimer);
    }
}

- (BOOL)supportsHaptics {
    return _supportsHaptics;
}

- (BOOL)isActive {
    return gActiveProcessing.load(std::memory_order_relaxed) ? YES : NO;
}

- (void)registerObservers {
    NSNotificationCenter *center = NSNotificationCenter.defaultCenter;
    [center addObserver:self
               selector:@selector(applicationDidEnterBackground:)
                   name:UIApplicationDidEnterBackgroundNotification
                 object:nil];
    [center addObserver:self
               selector:@selector(applicationWillEnterForeground:)
                   name:UIApplicationWillEnterForegroundNotification
                 object:nil];
    [center addObserver:self
               selector:@selector(applicationDidBecomeActive:)
                   name:UIApplicationDidBecomeActiveNotification
                 object:nil];
    [center addObserver:self
               selector:@selector(powerStateDidChange:)
                   name:NSProcessInfoPowerStateDidChangeNotification
                 object:nil];
    [center addObserver:self
               selector:@selector(audioSessionInterruption:)
                   name:AVAudioSessionInterruptionNotification
                 object:nil];
    [center addObserver:self
               selector:@selector(audioSessionRouteChanged:)
                   name:AVAudioSessionRouteChangeNotification
                 object:nil];
    [center addObserver:self
               selector:@selector(preferencesDidChange:)
                   name:YTKACEPreferencesDidChangeNotification
                 object:nil];
}

- (void)applicationDidEnterBackground:(__unused NSNotification *)notification {
    dispatch_async(_hapticsQueue, ^{
        self->_inBackground = YES;
        [self updateActiveStateOnQueue];
    });
}

- (void)applicationWillEnterForeground:(__unused NSNotification *)notification {
    dispatch_async(_hapticsQueue, ^{
        self->_inBackground = NO;
        self->_audioInterrupted = NO;
        [self updateActiveStateOnQueue];
    });
}

- (void)applicationDidBecomeActive:(__unused NSNotification *)notification {
    dispatch_async(_hapticsQueue, ^{
        self->_inBackground = NO;
        self->_audioInterrupted = NO;
        [self updateActiveStateOnQueue];
    });
}

- (void)powerStateDidChange:(__unused NSNotification *)notification {
    const BOOL lowPower = NSProcessInfo.processInfo.isLowPowerModeEnabled;
    dispatch_async(_hapticsQueue, ^{
        self->_lowPowerMode = lowPower;
        [self updateActiveStateOnQueue];
    });
}

- (void)audioSessionInterruption:(NSNotification *)notification {
    NSNumber *typeNumber = notification.userInfo[AVAudioSessionInterruptionTypeKey];
    if (![typeNumber isKindOfClass:NSNumber.class]) return;
    AVAudioSessionInterruptionType type =
        (AVAudioSessionInterruptionType)typeNumber.unsignedIntegerValue;
    dispatch_async(_hapticsQueue, ^{
        if (type == AVAudioSessionInterruptionTypeBegan) {
            self->_audioInterrupted = YES;
        } else if (type == AVAudioSessionInterruptionTypeEnded) {
            self->_audioInterrupted = NO;
        }
        [self updateActiveStateOnQueue];
    });
}

- (void)audioSessionRouteChanged:(__unused NSNotification *)notification {
    double sr = AVAudioSession.sharedInstance.sampleRate;
    if (sr >= 8000.0 && sr <= 192000.0) {
        gFallbackSampleRate.store(sr, std::memory_order_relaxed);
    }
}

- (void)preferencesDidChange:(NSNotification *)notification {
    NSString *key = notification.userInfo[@"key"];
    if (key.length != 0 &&
        ![key hasPrefix:@"YTKACE.Preference.MusicHaptics."] &&
        ![key isEqualToString:YTKACEMasterEnabledKey]) {
        return;
    }
    [self refreshConfiguration];
}

- (void)refreshConfiguration {
    const BOOL enabled = YTKACEFeatureEnabled(YTKACEMusicHapticsEnabledKey);

    id storedIntensity = YTKACEPreferenceObject(YTKACEMusicHapticsIntensityKey);
    float intensity = [storedIntensity respondsToSelector:@selector(floatValue)]
        ? [storedIntensity floatValue] : 1.0f;
    intensity = YTKACEClampFloat(intensity, 0.1f, 2.0f);

    id storedCutoff = YTKACEPreferenceObject(YTKACEMusicHapticsCutoffKey);
    double cutoff = [storedCutoff respondsToSelector:@selector(doubleValue)]
        ? [storedCutoff doubleValue] : 120.0;
    if (cutoff != 80.0 && cutoff != 120.0 && cutoff != 250.0) {
        cutoff = 120.0;
    }

    id storedKickBoost = YTKACEPreferenceObject(YTKACEMusicHapticsKickBoostKey);
    const BOOL kickBoost = [storedKickBoost respondsToSelector:@selector(boolValue)]
        ? [storedKickBoost boolValue] : YES;

    id storedDisableLowPower = YTKACEPreferenceObject(YTKACEMusicHapticsDisableLowPowerKey);
    const BOOL disableLowPower = [storedDisableLowPower respondsToSelector:@selector(boolValue)]
        ? [storedDisableLowPower boolValue] : YES;

    const BOOL lowPower = NSProcessInfo.processInfo.isLowPowerModeEnabled;
    double sr = AVAudioSession.sharedInstance.sampleRate;
    if (sr >= 8000.0 && sr <= 192000.0) {
        gFallbackSampleRate.store(sr, std::memory_order_relaxed);
    }

    gIntensityScale.store(intensity, std::memory_order_relaxed);
    gCutoffHz.store(cutoff, std::memory_order_relaxed);
    gKickBoostEnabled.store(kickBoost ? true : false, std::memory_order_relaxed);

    dispatch_async(_hapticsQueue, ^{
        self->_enabled = enabled;
        self->_disableInLowPowerMode = disableLowPower;
        self->_lowPowerMode = lowPower;
        [self updateActiveStateOnQueue];
    });
}

- (void)stopImmediately {
    gActiveProcessing.store(false, std::memory_order_release);
    dispatch_async(_hapticsQueue, ^{
        [self stopEngineOnQueue];
    });
}

#pragma mark - Serial Haptics Queue

- (void)updateActiveStateOnQueue {
    const BOOL shouldRun = _supportsHaptics &&
                           _enabled &&
                           !_inBackground &&
                           !_audioInterrupted &&
                           !(_disableInLowPowerMode && _lowPowerMode);

    const bool wasActive = gActiveProcessing.exchange(shouldRun ? true : false,
                                                      std::memory_order_acq_rel);
    if (!shouldRun) {
        gTargetIntensity.store(0.0f, std::memory_order_relaxed);
        gPendingKickIntensity.store(0.0f, std::memory_order_relaxed);
        gNeedsDSPReset.store(true, std::memory_order_relaxed);
        [self stopEngineOnQueue];
    } else if (!wasActive) {
        gNeedsDSPReset.store(true, std::memory_order_relaxed);
    }
}

- (void)armIdleTimerOnQueue {
    if (_idleTimer == nil || _idleTimerArmed) return;
    _idleTimerArmed = YES;
    dispatch_source_set_timer(_idleTimer,
                              dispatch_time(DISPATCH_TIME_NOW, (int64_t)(120 * NSEC_PER_MSEC)),
                              120 * NSEC_PER_MSEC,
                              30 * NSEC_PER_MSEC);
}

- (void)disarmIdleTimerOnQueue {
    if (_idleTimer == nil || !_idleTimerArmed) return;
    _idleTimerArmed = NO;
    dispatch_source_set_timer(_idleTimer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
}

- (BOOL)ensureEngineAndContinuousPlayerOnQueue {
    if (!_supportsHaptics || !gActiveProcessing.load(std::memory_order_relaxed)) {
        return NO;
    }

    const uint64_t nowNs = YTKACEMonotonicNowNs();
    if (!_engineRunning && _lastStartFailureNs != 0 &&
        (nowNs - _lastStartFailureNs) < kRestartBackoffNs) {
        return NO;
    }

    NSError *error = nil;
    if (_engine == nil) {
        CHHapticEngine *engine = [[CHHapticEngine alloc] initAndReturnError:&error];
        if (engine == nil || error != nil) {
            _lastStartFailureNs = nowNs;
            YTKACEDebugLog(@"musichaptics", @"engine init failed: %@", error.localizedDescription);
            return NO;
        }
        engine.playsHapticsOnly = YES;
        engine.autoShutdownEnabled = NO;

        __weak YTKACEMusicHapticsManager *weakSelf = self;
        engine.stoppedHandler = ^(CHHapticEngineStoppedReason reason) {
            YTKACEMusicHapticsManager *strongSelf = weakSelf;
            if (strongSelf == nil) return;
            dispatch_async(strongSelf->_hapticsQueue, ^{
                strongSelf->_engineRunning = NO;
                strongSelf->_continuousPlaying = NO;
                strongSelf->_lastSentIntensity = 0.0f;
                [strongSelf disarmIdleTimerOnQueue];
                YTKACEDebugLog(@"musichaptics", @"engine stopped reason=%ld", (long)reason);
            });
        };
        engine.resetHandler = ^{
            YTKACEMusicHapticsManager *strongSelf = weakSelf;
            if (strongSelf == nil) return;
            dispatch_async(strongSelf->_hapticsQueue, ^{
                strongSelf->_engineRunning = NO;
                strongSelf->_continuousPlaying = NO;
                strongSelf->_continuousPlayer = nil;
                strongSelf->_lastTransientPlayer = nil;
                strongSelf->_lastSentIntensity = 0.0f;
                [strongSelf disarmIdleTimerOnQueue];
                YTKACEDebugLog(@"musichaptics", @"engine reset");
            });
        };

        _engine = engine;
    }

    if (!_engineRunning) {
        error = nil;
        if (![_engine startAndReturnError:&error]) {
            _lastStartFailureNs = nowNs;
            YTKACEDebugLog(@"musichaptics", @"engine start failed: %@", error.localizedDescription);
            return NO;
        }
        _engineRunning = YES;
        _lastStartFailureNs = 0;
        [self armIdleTimerOnQueue];
    }

    if (_continuousPlayer == nil) {
        // Base intensity = 1.0 (multiplied by dynamic intensity control [0..1]).
        // Base sharpness = 0.0 (added to dynamic sharpness control [0..1]).
        // Initial dynamic parameter = 0.0 intensity so playback begins silently.
        CHHapticEventParameter *baseIntensity = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticIntensity value:1.0f];
        CHHapticEventParameter *baseSharpness = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticSharpness value:0.0f];
        CHHapticEvent *event = [[CHHapticEvent alloc]
            initWithEventType:CHHapticEventTypeHapticContinuous
                   parameters:@[baseIntensity, baseSharpness]
                 relativeTime:0.0
                     duration:kContinuousPatternDuration];
        CHHapticDynamicParameter *initialSilence = [[CHHapticDynamicParameter alloc]
            initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                          value:0.0f
                   relativeTime:0.0];

        error = nil;
        CHHapticPattern *pattern = [[CHHapticPattern alloc]
            initWithEvents:@[event]
                parameters:@[initialSilence]
                     error:&error];
        if (pattern == nil || error != nil) {
            YTKACEDebugLog(@"musichaptics", @"continuous pattern failed: %@", error.localizedDescription);
            return NO;
        }

        error = nil;
        id<CHHapticAdvancedPatternPlayer> player =
            [_engine createAdvancedPlayerWithPattern:pattern error:&error];
        if (player == nil || error != nil) {
            YTKACEDebugLog(@"musichaptics", @"continuous player failed: %@", error.localizedDescription);
            return NO;
        }
        player.loopEnabled = YES;
        player.loopEnd = kContinuousPatternDuration;
        _continuousPlayer = player;
        _continuousPlaying = NO;
    }

    if (!_continuousPlaying) {
        error = nil;
        if (![_continuousPlayer startAtTime:CHHapticTimeImmediate error:&error]) {
            _continuousPlaying = NO;
            _engineRunning = NO;
            _lastStartFailureNs = nowNs;
            YTKACEDebugLog(@"musichaptics", @"continuous start failed: %@", error.localizedDescription);
            return NO;
        }
        _continuousPlaying = YES;
        _lastSentIntensity = 0.0f;
        _lastSentSharpness = 0.0f;
    }

    return YES;
}

- (void)sendContinuousIntensity:(float)intensity sharpness:(float)sharpness {
    if (_continuousPlayer == nil || !_continuousPlaying) return;

    intensity = YTKACEClampFloat(intensity, 0.0f, 1.0f);
    sharpness = YTKACEClampFloat(sharpness, 0.0f, 1.0f);

    if (fabsf(intensity - _lastSentIntensity) < 0.008f &&
        fabsf(sharpness - _lastSentSharpness) < 0.015f &&
        !(intensity == 0.0f && _lastSentIntensity > 0.0f)) {
        return;
    }

    CHHapticDynamicParameter *intensityParam = [[CHHapticDynamicParameter alloc]
        initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                      value:intensity
               relativeTime:0.0];
    CHHapticDynamicParameter *sharpnessParam = [[CHHapticDynamicParameter alloc]
        initWithParameterID:CHHapticDynamicParameterIDHapticSharpnessControl
                      value:sharpness
               relativeTime:0.0];

    NSError *error = nil;
    if ([_continuousPlayer sendParameters:@[intensityParam, sharpnessParam]
                                   atTime:CHHapticTimeImmediate
                                    error:&error]) {
        _lastSentIntensity = intensity;
        _lastSentSharpness = sharpness;
    } else if (error != nil) {
        _continuousPlaying = NO;
        _engineRunning = NO;
        _lastStartFailureNs = YTKACEMonotonicNowNs();
    }
}

- (void)playTransientKickWithIntensity:(float)intensity sharpness:(float)sharpness {
    if (_engine == nil || !_engineRunning) return;

    intensity = YTKACEClampFloat(intensity, 0.05f, 1.0f);
    sharpness = YTKACEClampFloat(sharpness, 0.1f, 1.0f);

    CHHapticEventParameter *intensityParam = [[CHHapticEventParameter alloc]
        initWithParameterID:CHHapticEventParameterIDHapticIntensity value:intensity];
    CHHapticEventParameter *sharpnessParam = [[CHHapticEventParameter alloc]
        initWithParameterID:CHHapticEventParameterIDHapticSharpness value:sharpness];
    CHHapticEvent *kickEvent = [[CHHapticEvent alloc]
        initWithEventType:CHHapticEventTypeHapticTransient
               parameters:@[intensityParam, sharpnessParam]
             relativeTime:0.0];

    NSError *error = nil;
    CHHapticPattern *pattern = [[CHHapticPattern alloc]
        initWithEvents:@[kickEvent] parameters:@[] error:&error];
    if (pattern == nil || error != nil) return;

    id<CHHapticPatternPlayer> transientPlayer =
        [_engine createPlayerWithPattern:pattern error:&error];
    if (transientPlayer == nil || error != nil) return;

    if ([transientPlayer startAtTime:CHHapticTimeImmediate error:&error]) {
        // Retain the latest transient player so ARC does not cancel it prematurely.
        _lastTransientPlayer = transientPlayer;
    }
}

- (void)handleAudioSignalOnQueue {
    if (!gActiveProcessing.load(std::memory_order_relaxed)) {
        return;
    }

    const float intensity = gTargetIntensity.load(std::memory_order_relaxed);
    const float sharpness = gTargetSharpness.load(std::memory_order_relaxed);
    const float kickIntensity = gPendingKickIntensity.exchange(0.0f, std::memory_order_acq_rel);
    const float kickSharpness = gPendingKickSharpness.load(std::memory_order_relaxed);

    if (intensity <= 0.005f && kickIntensity <= 0.0f) {
        if (_continuousPlaying && _lastSentIntensity > 0.0f) {
            [self sendContinuousIntensity:0.0f sharpness:0.0f];
        }
        return;
    }

    if (![self ensureEngineAndContinuousPlayerOnQueue]) {
        return;
    }

    [self sendContinuousIntensity:intensity sharpness:sharpness];

    if (kickIntensity > 0.0f) {
        [self playTransientKickWithIntensity:kickIntensity sharpness:kickSharpness];
    }
}

- (void)handleIdleTickOnQueue {
    if (!_engineRunning) {
        [self disarmIdleTimerOnQueue];
        return;
    }

    const uint64_t nowNs = YTKACEMonotonicNowNs();
    const uint64_t lastAudioNs = gLastAudioTimeNs.load(std::memory_order_relaxed);
    const uint64_t elapsedNs = nowNs > lastAudioNs ? (nowNs - lastAudioNs) : 0;

    if (elapsedNs >= kSilenceGateDelayNs && _lastSentIntensity > 0.0f) {
        [self sendContinuousIntensity:0.0f sharpness:0.0f];
        gNeedsDSPReset.store(true, std::memory_order_relaxed);
    }

    if (elapsedNs >= kIdleShutdownDelayNs) {
        [self stopEngineOnQueue];
    }
}

- (void)stopEngineOnQueue {
    [self disarmIdleTimerOnQueue];
    if (_continuousPlayer != nil && _continuousPlaying) {
        NSError *error = nil;
        [_continuousPlayer stopAtTime:CHHapticTimeImmediate error:&error];
    }
    _continuousPlaying = NO;
    _lastSentIntensity = 0.0f;
    _lastSentSharpness = 0.0f;
    _lastTransientPlayer = nil;

    if (_engine != nil && _engineRunning) {
        _engineRunning = NO;
        [_engine stopWithCompletionHandler:^(__unused NSError * _Nullable error) {}];
    }
}

@end
