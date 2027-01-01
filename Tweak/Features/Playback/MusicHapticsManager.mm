#import "MusicHapticsManager.h"
#import "../../Runtime/Preferences.h"
#import "../Downloads/DownloadLog.h"

#import <Accelerate/Accelerate.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreHaptics/CoreHaptics.h>
#import <CoreMedia/CoreMedia.h>
#import <UIKit/UIKit.h>
#import <os/lock.h>

#import <atomic>
#import <deque>
#import <math.h>
#import <stdint.h>
#import <string.h>
#import <time.h>
#import <vector>

namespace {

constexpr uint64_t kDispatchThrottleNs = 20000000ULL;        // 50 Hz (within 30-60 Hz)
constexpr uint64_t kKickCooldownNs = 105000000ULL;           // ~9.5 Hz max kick transient rate
constexpr uint64_t kDrumCooldownNs = 85000000ULL;            // ~11.7 Hz max snare/percussion transient rate
constexpr uint64_t kSilenceGateDelayNs = 220000000ULL;       // 220 ms until continuous output mutes
constexpr uint64_t kIdleShutdownDelayNs = 3000000000ULL;     // 3.0 s until CHHapticEngine stops
constexpr uint64_t kRestartBackoffNs = 500000000ULL;         // 500 ms retry backoff on engine error
constexpr uint64_t kRealtimePriorityWindowNs = 150000000ULL; // 150 ms deduplication window
constexpr UInt32 kDSPChunkFrames = 256;
// Apple CoreHaptics enforces a strict 30-second maximum per CHHapticEventTypeHapticContinuous.
// Keeping event duration at 20s and looping at 18s stays safely under the cap with zero gap.
constexpr double kContinuousPatternDuration = 20.0;
constexpr double kContinuousLoopEnd = 18.0;
constexpr uint64_t kParamRefreshIntervalNs = 100000000ULL;   // Force-refresh dynamic params at >=10 Hz
constexpr size_t kMaxTimedFrames = 16384;                    // ~5.5 minutes of 20 ms lookahead frames
constexpr OSStatus kYTKACENoMoreInputData = 0x6E646174;      // 'ndat' (Apple QA1317 non-EOF sentinel)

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

// Configuration & lifecycle atomics read on real-time audio and playback queues.
std::atomic<bool> gActiveProcessing{false};
std::atomic<float> gIntensityScale{1.0f};
std::atomic<float> gBassGain{1.0f};
std::atomic<float> gKicksGain{1.0f};
std::atomic<float> gDrumsGain{0.8f};
std::atomic<float> gMelodyGain{0.8f};
std::atomic<float> gVocalsGain{0.8f};
std::atomic<double> gCutoffHz{120.0};
std::atomic<bool> gKickBoostEnabled{true};
std::atomic<double> gFallbackSampleRate{48000.0};
std::atomic<bool> gNeedsDSPReset{false};

// Real-time DSP -> CoreHaptics queue lock-free handoff atomics.
std::atomic<float> gRTBassEnergy{0.0f};
std::atomic<float> gRTVocalEnergy{0.0f};
std::atomic<float> gRTMelodyEnergy{0.0f};
std::atomic<float> gRTDrumEnergy{0.0f};
std::atomic<float> gRTPendingKick{0.0f};
std::atomic<float> gRTPendingDrum{0.0f};

std::atomic<uint64_t> gLastAudioTimeNs{0};
std::atomic<uint64_t> gLastRealtimeAudioNs{0};
std::atomic<uint64_t> gLastDispatchTimeNs{0};
std::atomic<void *> gSignalSourcePtr{nullptr};
std::atomic<void *> gTimedWakeSourcePtr{nullptr};

// Concise diagnostic counters.
std::atomic<bool> gLoggedRealtimeSource{false};
std::atomic<bool> gLoggedSBARPCMSource{false};
std::atomic<bool> gLoggedSBARCompressedSource{false};
std::atomic<uint32_t> gDecodedSampleBuffers{0};
std::atomic<uint32_t> gTimedHitCount{0};
std::atomic<uint32_t> gKickCount{0};
std::atomic<float> gPeakObservedIntensity{0.0f};
std::atomic<bool> gLoggedActiveStats{false};

// Non-blocking guard ensuring only one real-time audio callback updates DSP state at a time.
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

struct YTKACEBandEnergies {
    float bass;          // Low-end continuous energy [0..1]
    float vocals;        // Vocal presence continuous energy [0..1]
    float melody;        // Harmonic / synth / piano continuous energy [0..1]
    float drumBody;      // Short percussive groove energy [0..1]
    float kickTransient; // Bass kick onset strength [0..1]
    float drumTransient; // Snare / clap / hi-hat onset strength [0..1]
};

struct YTKACEMixedHaptic {
    float intensity;
    float sharpness;
    float transientIntensity;
    float transientSharpness;
};

static YTKACEMixedHaptic YTKACEMixBandEnergiesLive(const YTKACEBandEnergies &bands) {
    const float masterScale = gIntensityScale.load(std::memory_order_relaxed);
    const float bassGain = gBassGain.load(std::memory_order_relaxed);
    const float kicksGain = gKicksGain.load(std::memory_order_relaxed);
    const float drumsGain = gDrumsGain.load(std::memory_order_relaxed);
    const float melodyGain = gMelodyGain.load(std::memory_order_relaxed);
    const float vocalsGain = gVocalsGain.load(std::memory_order_relaxed);
    const bool kickBoost = gKickBoostEnabled.load(std::memory_order_relaxed);

    const float cBass = bands.bass * bassGain;
    const float cVocal = bands.vocals * vocalsGain;
    const float cMelody = bands.melody * melodyGain;
    const float cDrum = bands.drumBody * drumsGain;

    // Peak-preserving harmonic blend: strongest band leads while secondary bands
    // add fullness without flattening dynamics into constant 1.0 saturation.
    const float maxBand = fmaxf(fmaxf(cBass, cVocal), fmaxf(cMelody, cDrum));
    const float sumOthers = (cBass + cVocal + cMelody + cDrum) - maxBand;
    const float blended = maxBand + sumOthers * 0.35f;
    const float driven = blended * masterScale;
    const float intensity = driven > 0.0f
        ? YTKACEClampFloat((driven / (1.0f + 0.25f * driven)) * 1.25f, 0.0f, 1.0f)
        : 0.0f;

    // Energy-weighted tactile sharpness so each musical part has a distinct texture:
    // Bass = deep warm rumble (0.15), Vocals = silky mid (0.48),
    // Melody = bright crystalline (0.72), Drums = crisp percussive (0.90).
    const float totalWeight = cBass + cVocal + cMelody + cDrum;
    float sharpness = 0.30f;
    if (totalWeight > 0.001f) {
        sharpness = (cBass * 0.15f + cVocal * 0.48f + cMelody * 0.72f + cDrum * 0.90f) / totalWeight;
    }
    sharpness = YTKACEClampFloat(sharpness, 0.08f, 0.96f);

    // Combine transient pulses (deep kick thump vs crisp snare/percussion snap).
    const float kickInt = (kickBoost && kicksGain > 0.0f && bands.kickTransient > 0.0f)
        ? YTKACEClampFloat(bands.kickTransient * kicksGain * masterScale, 0.22f, 1.0f)
        : 0.0f;
    const float drumInt = (drumsGain > 0.0f && bands.drumTransient > 0.0f)
        ? YTKACEClampFloat(bands.drumTransient * drumsGain * masterScale, 0.18f, 0.95f)
        : 0.0f;

    float transientInt = 0.0f;
    float transientSharp = 0.60f;
    if (kickInt > 0.0f && drumInt > 0.0f) {
        transientInt = fmaxf(kickInt, drumInt);
        transientSharp = (kickInt * 0.55f + drumInt * 0.92f) / (kickInt + drumInt);
    } else if (kickInt > 0.0f) {
        transientInt = kickInt;
        transientSharp = 0.55f;
    } else if (drumInt > 0.0f) {
        transientInt = drumInt;
        transientSharp = 0.92f;
    }

    return {intensity, sharpness, transientInt, transientSharp};
}

enum class YTKACEBiquadType {
    LowPass,
    BandPass,
    HighPass,
};

struct YTKACEBiquadFilter {
    double coeffs[5] = {1.0, 0.0, 0.0, 0.0, 0.0}; // {b0, b1, b2, a1, a2}
    double x1 = 0.0;
    double x2 = 0.0;
    double y1 = 0.0;
    double y2 = 0.0;

    void reset() {
        x1 = 0.0;
        x2 = 0.0;
        y1 = 0.0;
        y2 = 0.0;
    }

    void configure(YTKACEBiquadType type, double sr, double fc, double q) {
        if (sr < 8000.0 || sr > 192000.0) sr = 48000.0;
        const double nyquist = sr * 0.45;
        if (fc < 30.0) fc = 30.0;
        if (fc > nyquist) fc = nyquist;

        const double omega = 2.0 * M_PI * fc / sr;
        const double sinW = sin(omega);
        const double cosW = cos(omega);
        const double alpha = sinW / (2.0 * q);
        const double a0 = 1.0 + alpha;

        switch (type) {
            case YTKACEBiquadType::LowPass:
                coeffs[0] = ((1.0 - cosW) * 0.5) / a0;
                coeffs[1] = (1.0 - cosW) / a0;
                coeffs[2] = ((1.0 - cosW) * 0.5) / a0;
                break;
            case YTKACEBiquadType::BandPass:
                // Constant 0 dB peak gain at center frequency fc.
                coeffs[0] = alpha / a0;
                coeffs[1] = 0.0;
                coeffs[2] = -alpha / a0;
                break;
            case YTKACEBiquadType::HighPass:
                coeffs[0] = ((1.0 + cosW) * 0.5) / a0;
                coeffs[1] = -(1.0 + cosW) / a0;
                coeffs[2] = ((1.0 + cosW) * 0.5) / a0;
                break;
        }
        coeffs[3] = (-2.0 * cosW) / a0;
        coeffs[4] = (1.0 - alpha) / a0;
        reset();
    }

    double processChunkSumSq(const double *samples, UInt32 n, double *inScratch, double *outScratch) {
        inScratch[0] = x2;
        inScratch[1] = x1;
        memcpy(inScratch + 2, samples, n * sizeof(double));

        outScratch[0] = y2;
        outScratch[1] = y1;

        vDSP_deq22D(inScratch, 1, coeffs, outScratch, 1, n);

        x2 = YTKACEFlushDenormal(inScratch[n]);
        x1 = YTKACEFlushDenormal(inScratch[n + 1]);
        y2 = YTKACEFlushDenormal(outScratch[n]);
        y1 = YTKACEFlushDenormal(outScratch[n + 1]);

        double sumSq = 0.0;
        vDSP_svesqD(outScratch + 2, 1, &sumSq, n);
        return sumSq;
    }
};

struct YTKACEMultiBandDSP {
    double sampleRate = 0.0;
    double bassCutoffHz = 0.0;

    YTKACEBiquadFilter bassLPF;
    YTKACEBiquadFilter vocalBPF;
    YTKACEBiquadFilter melodyLowBPF;
    YTKACEBiquadFilter melodyHighBPF;
    YTKACEBiquadFilter drumHPF;

    float bassEnv = 0.0f;
    float slowBassBaseline = 0.0f;
    float vocalEnv = 0.0f;
    float melodyEnv = 0.0f;
    float drumBodyEnv = 0.0f;
    float slowDrumBaseline = 0.0f;

    double lastKickSec = -10.0;
    uint64_t lastKickNs = 0;
    double lastDrumSec = -10.0;
    uint64_t lastDrumNs = 0;

    void resetHistory() {
        bassLPF.reset();
        vocalBPF.reset();
        melodyLowBPF.reset();
        melodyHighBPF.reset();
        drumHPF.reset();
        bassEnv = 0.0f;
        slowBassBaseline = 0.0f;
        vocalEnv = 0.0f;
        melodyEnv = 0.0f;
        drumBodyEnv = 0.0f;
        slowDrumBaseline = 0.0f;
        lastKickSec = -10.0;
        lastDrumSec = -10.0;
    }

    void updateFiltersIfNeeded(double sr, double bassFc) {
        if (sr < 8000.0 || sr > 192000.0) sr = 48000.0;
        const bool srChanged = fabs(sr - sampleRate) >= 1.0;
        const bool bassChanged = fabs(bassFc - bassCutoffHz) >= 0.5;
        if (!srChanged && !bassChanged) return;

        constexpr double kButterworthQ = 0.70710678118654752440;
        bassLPF.configure(YTKACEBiquadType::LowPass, sr, bassFc, kButterworthQ);
        bassCutoffHz = bassFc;

        if (srChanged) {
            // Vocals: primary human & Vocaloid formant region (~550 Hz - 2.2 kHz).
            vocalBPF.configure(YTKACEBiquadType::BandPass, sr, 1150.0, 0.85);
            // Melody: warm chord body (~200-560 Hz) + bright synth/piano/bell leads (~1.8-5.0 kHz).
            melodyLowBPF.configure(YTKACEBiquadType::BandPass, sr, 360.0, 0.90);
            melodyHighBPF.configure(YTKACEBiquadType::BandPass, sr, 3200.0, 0.90);
            // Drums & percussion: snares, claps, rimshots, hi-hats (> 2.2 kHz).
            drumHPF.configure(YTKACEBiquadType::HighPass, sr, 2200.0, kButterworthQ);
            sampleRate = sr;
        }
    }

    YTKACEBandEnergies analyzeMonoFloats(const float *mono,
                                         UInt32 frameCount,
                                         double sr,
                                         double bassFc,
                                         bool useMediaTimestamp,
                                         double mediaTimeSec,
                                         uint64_t monotonicNowNs) {
        YTKACEBandEnergies out{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (mono == nullptr || frameCount == 0) return out;

        updateFiltersIfNeeded(sr, bassFc);

        float cleanChunk[kDSPChunkFrames];
        double monoDouble[kDSPChunkFrames];
        double inScratch[kDSPChunkFrames + 2];
        double outScratch[kDSPChunkFrames + 2];

        double bassSumSq = 0.0;
        double vocalSumSq = 0.0;
        double melodyLowSumSq = 0.0;
        double melodyHighSumSq = 0.0;
        double drumSumSq = 0.0;
        UInt32 processed = 0;

        while (processed < frameCount) {
            const UInt32 remaining = frameCount - processed;
            const UInt32 n = remaining < kDSPChunkFrames ? remaining : kDSPChunkFrames;

            for (UInt32 i = 0; i < n; ++i) {
                const float s = mono[processed + i];
                cleanChunk[i] = isfinite(s) ? s : 0.0f;
            }
            vDSP_vspdp(cleanChunk, 1, monoDouble, 1, n);

            bassSumSq += bassLPF.processChunkSumSq(monoDouble, n, inScratch, outScratch);
            vocalSumSq += vocalBPF.processChunkSumSq(monoDouble, n, inScratch, outScratch);
            melodyLowSumSq += melodyLowBPF.processChunkSumSq(monoDouble, n, inScratch, outScratch);
            melodyHighSumSq += melodyHighBPF.processChunkSumSq(monoDouble, n, inScratch, outScratch);
            drumSumSq += drumHPF.processChunkSumSq(monoDouble, n, inScratch, outScratch);

            processed += n;
        }

        const double invFrames = 1.0 / static_cast<double>(processed);
        const float dt = static_cast<float>(processed) / static_cast<float>(sampleRate);

        const float bassRMS = sqrtf(static_cast<float>(bassSumSq * invFrames));
        const float vocalRMS = sqrtf(static_cast<float>(vocalSumSq * invFrames));
        const float melodyRMS = sqrtf(static_cast<float>(
            (melodyLowSumSq * 0.55 + melodyHighSumSq * 1.45) * invFrames));
        const float drumRMS = sqrtf(static_cast<float>(drumSumSq * invFrames));

        // 1. Bass continuous envelope (14 ms attack / 110 ms release).
        float bassTarget = 0.0f;
        if (bassRMS > 0.006f) {
            const float norm = YTKACEClampFloat((bassRMS - 0.006f) / 0.22f, 0.0f, 1.0f);
            bassTarget = powf(norm, 0.68f);
        }
        const float bassAlpha = 1.0f - expf(-dt / (bassTarget > bassEnv ? 0.014f : 0.110f));
        bassEnv += bassAlpha * (bassTarget - bassEnv);
        if (bassEnv < 0.002f) bassEnv = 0.0f;
        out.bass = bassEnv;

        // 2. Kicks transient onset detector on bass band.
        const float prevBassBase = slowBassBaseline;
        slowBassBaseline += (1.0f - expf(-dt / 0.180f)) * (bassRMS - slowBassBaseline);
        const float bassDelta = bassRMS - prevBassBase;
        const float bassRatio = bassRMS / (prevBassBase + 0.010f);
        const bool kickReady = useMediaTimestamp
            ? (mediaTimeSec - lastKickSec >= 0.105 || mediaTimeSec < lastKickSec)
            : (monotonicNowNs >= lastKickNs && (monotonicNowNs - lastKickNs) >= kKickCooldownNs);
        if (bassRMS > 0.028f && bassDelta > 0.022f && bassRatio > 1.42f && kickReady) {
            if (useMediaTimestamp) {
                lastKickSec = mediaTimeSec;
            } else {
                lastKickNs = monotonicNowNs;
            }
            out.kickTransient = YTKACEClampFloat(0.30f + bassDelta * 4.5f, 0.25f, 1.0f);
        }

        // 3. Vocals expressive envelope (24 ms attack / 140 ms release).
        float vocalTarget = 0.0f;
        if (vocalRMS > 0.0045f) {
            const float norm = YTKACEClampFloat((vocalRMS - 0.0045f) / 0.13f, 0.0f, 1.0f);
            vocalTarget = powf(norm, 0.65f);
        }
        const float vocalAlpha = 1.0f - expf(-dt / (vocalTarget > vocalEnv ? 0.024f : 0.140f));
        vocalEnv += vocalAlpha * (vocalTarget - vocalEnv);
        if (vocalEnv < 0.002f) vocalEnv = 0.0f;
        out.vocals = vocalEnv;

        // 4. Melody note-tracking envelope (12 ms attack / 125 ms release).
        float melodyTarget = 0.0f;
        if (melodyRMS > 0.004f) {
            const float norm = YTKACEClampFloat((melodyRMS - 0.004f) / 0.12f, 0.0f, 1.0f);
            melodyTarget = powf(norm, 0.65f);
        }
        const float melodyAlpha = 1.0f - expf(-dt / (melodyTarget > melodyEnv ? 0.012f : 0.125f));
        melodyEnv += melodyAlpha * (melodyTarget - melodyEnv);
        if (melodyEnv < 0.002f) melodyEnv = 0.0f;
        out.melody = melodyEnv;

        // 5. Drums & Percussion (snare/clap/hi-hat percussive onset + short groove body).
        const float prevDrumBase = slowDrumBaseline;
        slowDrumBaseline += (1.0f - expf(-dt / 0.140f)) * (drumRMS - slowDrumBaseline);
        const float drumDelta = drumRMS - prevDrumBase;
        const float drumRatio = drumRMS / (prevDrumBase + 0.006f);

        float drumBodyTarget = 0.0f;
        if (drumDelta > 0.003f) {
            const float norm = YTKACEClampFloat((drumDelta - 0.003f) / 0.055f, 0.0f, 1.0f);
            drumBodyTarget = powf(norm, 0.72f);
        }
        const float drumBodyAlpha = 1.0f - expf(-dt / (drumBodyTarget > drumBodyEnv ? 0.008f : 0.055f));
        drumBodyEnv += drumBodyAlpha * (drumBodyTarget - drumBodyEnv);
        if (drumBodyEnv < 0.002f) drumBodyEnv = 0.0f;
        out.drumBody = drumBodyEnv;

        const bool drumReady = useMediaTimestamp
            ? (mediaTimeSec - lastDrumSec >= 0.085 || mediaTimeSec < lastDrumSec)
            : (monotonicNowNs >= lastDrumNs && (monotonicNowNs - lastDrumNs) >= kDrumCooldownNs);
        if (drumRMS > 0.012f && drumDelta > 0.008f && drumRatio > 1.45f && drumReady) {
            if (useMediaTimestamp) {
                lastDrumSec = mediaTimeSec;
            } else {
                lastDrumNs = monotonicNowNs;
            }
            out.drumTransient = YTKACEClampFloat(0.24f + drumDelta * 8.5f, 0.22f, 1.0f);
        }

        return out;
    }
};

YTKACEMultiBandDSP gRealtimeDSPState;
YTKACEMultiBandDSP gDecoderDSPState;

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

#pragma mark - Timed Haptic Ring & AudioConverter Decoder (AVSampleBufferAudioRenderer)

struct YTKACETimedHapticFrame {
    double ptsSec;
    YTKACEBandEnergies bands;
};

os_unfair_lock gTimedRingLock = OS_UNFAIR_LOCK_INIT;
std::deque<YTKACETimedHapticFrame> gTimedFrames;
CMTimebaseRef gActiveTimebase = nullptr;

static dispatch_queue_t YTKACEDecoderQueue(void) {
    static dispatch_queue_t queue = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0);
        queue = dispatch_queue_create("com.ytkace.musichaptics.decoder", attr);
    });
    return queue;
}

struct YTKACEAudioDecoderState {
    AudioConverterRef converter = nullptr;
    AudioStreamBasicDescription srcFormat{};
    AudioStreamBasicDescription dstFormat{};
    size_t cookieSize = 0;
    double expectedNextPts = -1.0;

    void dispose() {
        if (converter != nullptr) {
            AudioConverterDispose(converter);
            converter = nullptr;
        }
        memset(&srcFormat, 0, sizeof(srcFormat));
        memset(&dstFormat, 0, sizeof(dstFormat));
        cookieSize = 0;
        expectedNextPts = -1.0;
    }

    void reset() {
        if (converter != nullptr) {
            AudioConverterReset(converter);
        }
        expectedNextPts = -1.0;
        gDecoderDSPState.resetHistory();
    }

    bool prepare(const AudioStreamBasicDescription &src, const void *cookie, size_t cSize) {
        if (converter != nullptr &&
            srcFormat.mFormatID == src.mFormatID &&
            srcFormat.mFormatFlags == src.mFormatFlags &&
            fabs(srcFormat.mSampleRate - src.mSampleRate) < 1.0 &&
            srcFormat.mChannelsPerFrame == src.mChannelsPerFrame &&
            srcFormat.mFramesPerPacket == src.mFramesPerPacket &&
            srcFormat.mBytesPerPacket == src.mBytesPerPacket &&
            cookieSize == cSize) {
            return true;
        }

        dispose();

        const UInt32 candidateChannels[2] = {
            1,
            src.mChannelsPerFrame > 0 ? src.mChannelsPerFrame : 2
        };

        for (UInt32 ch : candidateChannels) {
            AudioStreamBasicDescription dst{};
            dst.mSampleRate = src.mSampleRate;
            dst.mFormatID = kAudioFormatLinearPCM;
            dst.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
            dst.mBitsPerChannel = 32;
            dst.mChannelsPerFrame = ch;
            dst.mFramesPerPacket = 1;
            dst.mBytesPerFrame = sizeof(float) * ch;
            dst.mBytesPerPacket = sizeof(float) * ch;

            AudioConverterRef created = nullptr;
            OSStatus st = AudioConverterNew(&src, &dst, &created);
            if (st == noErr && created != nullptr) {
                if (cookie != nullptr && cSize > 0) {
                    AudioConverterSetProperty(created,
                                              kAudioConverterDecompressionMagicCookie,
                                              static_cast<UInt32>(cSize),
                                              cookie);
                }
                UInt32 actualSize = sizeof(dst);
                AudioConverterGetProperty(created,
                                          kAudioConverterCurrentOutputStreamDescription,
                                          &actualSize,
                                          &dst);
                converter = created;
                srcFormat = src;
                dstFormat = dst;
                cookieSize = cSize;
                return true;
            }
        }
        return false;
    }
};

YTKACEAudioDecoderState gAudioDecoder;

struct YTKACEConverterInputContext {
    const uint8_t *data;
    size_t dataSize;
    const AudioStreamPacketDescription *descs;
    size_t packetCount;
    size_t nextPacket;
    AudioStreamPacketDescription currentDesc;
};

static OSStatus YTKACEConverterInputProc(AudioConverterRef inAudioConverter,
                                         UInt32 *ioNumberDataPackets,
                                         AudioBufferList *ioData,
                                         AudioStreamPacketDescription **outDataPacketDescription,
                                         void *inUserData) {
    (void)inAudioConverter;
    YTKACEConverterInputContext *ctx = static_cast<YTKACEConverterInputContext *>(inUserData);
    if (ctx == nullptr || ctx->nextPacket >= ctx->packetCount) {
        // Return a custom non-zero status (Apple QA1317) instead of noErr so
        // AudioConverter does not enter permanent EOF between CMSampleBuffers.
        *ioNumberDataPackets = 0;
        ioData->mBuffers[0].mData = nullptr;
        ioData->mBuffers[0].mDataByteSize = 0;
        return kYTKACENoMoreInputData;
    }

    const AudioStreamPacketDescription &desc = ctx->descs[ctx->nextPacket];
    if (desc.mStartOffset < 0 ||
        static_cast<size_t>(desc.mStartOffset) + desc.mDataByteSize > ctx->dataSize) {
        *ioNumberDataPackets = 0;
        ioData->mBuffers[0].mData = nullptr;
        ioData->mBuffers[0].mDataByteSize = 0;
        return kYTKACENoMoreInputData;
    }

    ioData->mBuffers[0].mData = const_cast<uint8_t *>(ctx->data + desc.mStartOffset);
    ioData->mBuffers[0].mDataByteSize = desc.mDataByteSize;

    if (outDataPacketDescription != nullptr) {
        ctx->currentDesc.mStartOffset = 0;
        ctx->currentDesc.mVariableFramesInPacket = desc.mVariableFramesInPacket;
        ctx->currentDesc.mDataByteSize = desc.mDataByteSize;
        *outDataPacketDescription = &ctx->currentDesc;
    }

    *ioNumberDataPackets = 1;
    ctx->nextPacket++;
    return noErr;
}

static void YTKACEPushTimedMonoPCM(const float *mono,
                                   size_t totalFrames,
                                   double sampleRate,
                                   double startPtsSec) {
    if (mono == nullptr || totalFrames == 0 || sampleRate < 8000.0) return;

    if (gAudioDecoder.expectedNextPts >= 0.0 &&
        fabs(startPtsSec - gAudioDecoder.expectedNextPts) > 0.30) {
        gDecoderDSPState.resetHistory();
    }
    gAudioDecoder.expectedNextPts = startPtsSec + static_cast<double>(totalFrames) / sampleRate;

    const double cutoffHz = gCutoffHz.load(std::memory_order_relaxed);
    const size_t windowFrames = static_cast<size_t>(
        fmax(256.0, round(sampleRate * 0.020))); // 20 ms slices (50 Hz)

    std::vector<YTKACETimedHapticFrame> batch;
    batch.reserve((totalFrames / windowFrames) + 2);

    size_t offset = 0;
    while (offset < totalFrames) {
        const size_t n = (totalFrames - offset) < windowFrames
            ? (totalFrames - offset) : windowFrames;
        const double slicePts = startPtsSec + static_cast<double>(offset) / sampleRate;
        const YTKACEBandEnergies bands = gDecoderDSPState.analyzeMonoFloats(
            mono + offset,
            static_cast<UInt32>(n),
            sampleRate,
            cutoffHz,
            true,
            slicePts,
            0);
        batch.push_back({slicePts, bands});
        offset += n;
    }

    if (batch.empty()) return;

    os_unfair_lock_lock(&gTimedRingLock);
    // Trim any overlapping future frames if YouTube re-enqueued after a quality/bitrate switch.
    const double batchStartPts = batch.front().ptsSec;
    while (!gTimedFrames.empty() && gTimedFrames.back().ptsSec >= batchStartPts - 0.005) {
        gTimedFrames.pop_back();
    }
    // Prune already-played frames if approaching capacity; never evict currently playing audio.
    if (gTimedFrames.size() + batch.size() > kMaxTimedFrames && gActiveTimebase != nullptr) {
        const CMTime nowCM = CMTimebaseGetTime(gActiveTimebase);
        if (CMTIME_IS_NUMERIC(nowCM)) {
            const double pruneBefore = CMTimeGetSeconds(nowCM) - 0.5;
            while (!gTimedFrames.empty() && gTimedFrames.front().ptsSec < pruneBefore) {
                gTimedFrames.pop_front();
            }
        }
    }
    for (const YTKACETimedHapticFrame &frame : batch) {
        if (gTimedFrames.size() >= kMaxTimedFrames) {
            break;
        }
        gTimedFrames.push_back(frame);
    }
    os_unfair_lock_unlock(&gTimedRingLock);

    gDecodedSampleBuffers.fetch_add(1, std::memory_order_relaxed);

    void *rawWake = gTimedWakeSourcePtr.load(std::memory_order_acquire);
    if (rawWake != nullptr) {
        dispatch_source_merge_data((__bridge dispatch_source_t)rawWake, 1);
    }
}

static void YTKACEDecodeSampleBufferOnQueue(CMSampleBufferRef sb) {
    if (sb == nullptr || !gActiveProcessing.load(std::memory_order_relaxed)) {
        return;
    }

    CMFormatDescriptionRef fmt = CMSampleBufferGetFormatDescription(sb);
    if (fmt == nullptr) return;
    const AudioStreamBasicDescription *srcASBD =
        CMAudioFormatDescriptionGetStreamBasicDescription(fmt);
    if (srcASBD == nullptr || srcASBD->mSampleRate < 8000.0) return;

    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
    if (!CMTIME_IS_NUMERIC(pts)) return;
    const double startPtsSec = CMTimeGetSeconds(pts);

    // Path 1: Linear PCM CMSampleBuffer.
    if (srcASBD->mFormatID == kAudioFormatLinearPCM) {
        if (!gLoggedSBARPCMSource.exchange(true, std::memory_order_relaxed)) {
            YTKACEDownloadLog(@"musichaptics", @"audio source=sbar-pcm sr=%.0f ch=%u bits=%u",
                              srcASBD->mSampleRate,
                              (unsigned)srcASBD->mChannelsPerFrame,
                              (unsigned)srcASBD->mBitsPerChannel);
        }

        size_t ablSize = 0;
        OSStatus st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sb, &ablSize, nullptr, 0,
            kCFAllocatorDefault, kCFAllocatorDefault, 0, nullptr);
        if (st != noErr || ablSize == 0) return;

        std::vector<uint8_t> ablStorage(ablSize);
        AudioBufferList *abl = reinterpret_cast<AudioBufferList *>(ablStorage.data());
        CMBlockBufferRef blockBuffer = nullptr;
        st = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sb, nullptr, abl, ablSize,
            kCFAllocatorDefault, kCFAllocatorDefault,
            kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            &blockBuffer);
        if (st != noErr || blockBuffer == nullptr) return;

        const CMItemCount numSamples = CMSampleBufferGetNumSamples(sb);
        if (numSamples > 0) {
            const UInt32 totalFrames = static_cast<UInt32>(numSamples);
            std::vector<float> mono(totalFrames);
            UInt32 extracted = 0;
            while (extracted < totalFrames) {
                const UInt32 n = (totalFrames - extracted) < kDSPChunkFrames
                    ? (totalFrames - extracted) : kDSPChunkFrames;
                if (!YTKACEExtractMonoChunk(abl, extracted, n, *srcASBD, mono.data() + extracted)) {
                    break;
                }
                extracted += n;
            }
            if (extracted > 0) {
                YTKACEPushTimedMonoPCM(mono.data(), extracted, srcASBD->mSampleRate, startPtsSec);
            }
        }
        CFRelease(blockBuffer);
        return;
    }

    // Path 2: Compressed audio (AAC / HE-AAC / Opus / etc.) decoded via AudioConverter.
    CMBlockBufferRef dataBuf = CMSampleBufferGetDataBuffer(sb);
    if (dataBuf == nullptr) return;
    const size_t dataLen = CMBlockBufferGetDataLength(dataBuf);
    if (dataLen == 0) return;

    std::vector<uint8_t> packetBytes(dataLen);
    if (CMBlockBufferCopyDataBytes(dataBuf, 0, dataLen, packetBytes.data()) != kCMBlockBufferNoErr) {
        return;
    }

    size_t pktDescSize = 0;
    std::vector<AudioStreamPacketDescription> packetDescs;
    if (CMSampleBufferGetAudioStreamPacketDescriptions(sb, 0, nullptr, &pktDescSize) == noErr &&
        pktDescSize >= sizeof(AudioStreamPacketDescription)) {
        const size_t count = pktDescSize / sizeof(AudioStreamPacketDescription);
        packetDescs.resize(count);
        if (CMSampleBufferGetAudioStreamPacketDescriptions(
                sb, pktDescSize, packetDescs.data(), nullptr) != noErr) {
            packetDescs.clear();
        }
    }
    if (packetDescs.empty()) {
        if (srcASBD->mBytesPerPacket > 0) {
            const size_t pktCount = dataLen / srcASBD->mBytesPerPacket;
            packetDescs.reserve(pktCount);
            for (size_t i = 0; i < pktCount; ++i) {
                AudioStreamPacketDescription d{};
                d.mStartOffset = static_cast<SInt64>(i * srcASBD->mBytesPerPacket);
                d.mVariableFramesInPacket = srcASBD->mFramesPerPacket;
                d.mDataByteSize = srcASBD->mBytesPerPacket;
                packetDescs.push_back(d);
            }
        } else {
            AudioStreamPacketDescription single{};
            single.mStartOffset = 0;
            single.mVariableFramesInPacket = 0;
            single.mDataByteSize = static_cast<UInt32>(dataLen);
            packetDescs.push_back(single);
        }
    }

    size_t cookieSize = 0;
    const void *cookie = CMAudioFormatDescriptionGetMagicCookie(fmt, &cookieSize);
    if (!gAudioDecoder.prepare(*srcASBD, cookie, cookieSize)) {
        return;
    }

    if (!gLoggedSBARCompressedSource.exchange(true, std::memory_order_relaxed)) {
        YTKACEDownloadLog(@"musichaptics", @"audio source=sbar-compressed fmt=0x%08x sr=%.0f outSr=%.0f ch=%u",
                          (unsigned)srcASBD->mFormatID,
                          srcASBD->mSampleRate,
                          gAudioDecoder.dstFormat.mSampleRate,
                          (unsigned)gAudioDecoder.dstFormat.mChannelsPerFrame);
    }

    const UInt32 dstChannels = gAudioDecoder.dstFormat.mChannelsPerFrame > 0
        ? gAudioDecoder.dstFormat.mChannelsPerFrame : 1;
    const double dstSampleRate = gAudioDecoder.dstFormat.mSampleRate >= 8000.0
        ? gAudioDecoder.dstFormat.mSampleRate : srcASBD->mSampleRate;

    YTKACEConverterInputContext inputCtx{};
    inputCtx.data = packetBytes.data();
    inputCtx.dataSize = packetBytes.size();
    inputCtx.descs = packetDescs.data();
    inputCtx.packetCount = packetDescs.size();
    inputCtx.nextPacket = 0;

    constexpr UInt32 kDecodeBlockFrames = 2048;
    std::vector<float> chunkBuf(kDecodeBlockFrames * dstChannels);
    std::vector<float> monoPCM;
    monoPCM.reserve(packetDescs.size() * 1024);

    while (true) {
        AudioBufferList outABL{};
        outABL.mNumberBuffers = 1;
        outABL.mBuffers[0].mNumberChannels = dstChannels;
        outABL.mBuffers[0].mDataByteSize = static_cast<UInt32>(chunkBuf.size() * sizeof(float));
        outABL.mBuffers[0].mData = chunkBuf.data();

        UInt32 outFrames = kDecodeBlockFrames;
        OSStatus convSt = AudioConverterFillComplexBuffer(
            gAudioDecoder.converter,
            YTKACEConverterInputProc,
            &inputCtx,
            &outFrames,
            &outABL,
            nullptr);

        if (outFrames > 0) {
            if (dstChannels == 1) {
                monoPCM.insert(monoPCM.end(), chunkBuf.begin(), chunkBuf.begin() + outFrames);
            } else {
                const float invCh = 1.0f / static_cast<float>(dstChannels);
                const size_t oldSize = monoPCM.size();
                monoPCM.resize(oldSize + outFrames);
                for (UInt32 i = 0; i < outFrames; ++i) {
                    float sum = 0.0f;
                    const UInt32 base = i * dstChannels;
                    for (UInt32 c = 0; c < dstChannels; ++c) {
                        sum += chunkBuf[base + c];
                    }
                    monoPCM[oldSize + i] = sum * invCh;
                }
            }
        }

        if (convSt == kYTKACENoMoreInputData || outFrames == 0) {
            break;
        }
        if (convSt != noErr) {
            AudioConverterReset(gAudioDecoder.converter);
            break;
        }
    }

    if (!monoPCM.empty()) {
        YTKACEPushTimedMonoPCM(monoPCM.data(), monoPCM.size(), dstSampleRate, startPtsSec);
    }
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
        gRealtimeDSPState.resetHistory();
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

    constexpr UInt32 kMaxStackMono = 2048;
    float monoStack[kMaxStackMono];
    const UInt32 cappedFrames = frameCount < kMaxStackMono ? frameCount : kMaxStackMono;

    UInt32 extracted = 0;
    while (extracted < cappedFrames) {
        const UInt32 remaining = cappedFrames - extracted;
        const UInt32 n = remaining < kDSPChunkFrames ? remaining : kDSPChunkFrames;
        if (!YTKACEExtractMonoChunk(bufferList, extracted, n, effectiveFormat, monoStack + extracted)) {
            break;
        }
        extracted += n;
    }

    if (extracted == 0) {
        return;
    }

    const uint64_t nowNs = YTKACEMonotonicNowNs();
    const YTKACEBandEnergies bands = gRealtimeDSPState.analyzeMonoFloats(
        monoStack,
        extracted,
        effectiveFormat.mSampleRate,
        gCutoffHz.load(std::memory_order_relaxed),
        false,
        0.0,
        nowNs);

    gLastAudioTimeNs.store(nowNs, std::memory_order_relaxed);
    gLastRealtimeAudioNs.store(nowNs, std::memory_order_relaxed);
    gRTBassEnergy.store(bands.bass, std::memory_order_relaxed);
    gRTVocalEnergy.store(bands.vocals, std::memory_order_relaxed);
    gRTMelodyEnergy.store(bands.melody, std::memory_order_relaxed);
    gRTDrumEnergy.store(bands.drumBody, std::memory_order_relaxed);

    if (bands.kickTransient > 0.0f) {
        YTKACEAtomicMaxFloat(gRTPendingKick, bands.kickTransient);
    }
    if (bands.drumTransient > 0.0f) {
        YTKACEAtomicMaxFloat(gRTPendingDrum, bands.drumTransient);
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

void YTKACEMusicHapticsProcessSampleBuffer(CMSampleBufferRef sampleBuffer,
                                           CMTimebaseRef timebase) {
    if (sampleBuffer == nullptr || !gActiveProcessing.load(std::memory_order_relaxed)) {
        return;
    }

    if (timebase != nullptr) {
        os_unfair_lock_lock(&gTimedRingLock);
        if (gActiveTimebase != timebase) {
            if (gActiveTimebase != nullptr) {
                CFRelease(gActiveTimebase);
            }
            CFRetain(timebase);
            gActiveTimebase = timebase;
            gTimedFrames.clear();
        }
        os_unfair_lock_unlock(&gTimedRingLock);
    }

    CFRetain(sampleBuffer);
    dispatch_async(YTKACEDecoderQueue(), ^{
        YTKACEDecodeSampleBufferOnQueue(sampleBuffer);
        CFRelease(sampleBuffer);
    });
}

void YTKACEMusicHapticsFlushSampleBufferQueue(void) {
    os_unfair_lock_lock(&gTimedRingLock);
    gTimedFrames.clear();
    os_unfair_lock_unlock(&gTimedRingLock);

    dispatch_async(YTKACEDecoderQueue(), ^{
        gAudioDecoder.reset();
    });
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
    dispatch_source_t _timedWakeSource;
    dispatch_source_t _timedPlaybackTimer;
    dispatch_source_t _idleTimer;
    BOOL _timedPlaybackArmed;
    BOOL _idleTimerArmed;

    CHHapticEngine *_engine;
    id<CHHapticAdvancedPatternPlayer> _continuousPlayer;
    id<CHHapticPatternPlayer> _lastTransientPlayer;
    BOOL _engineRunning;
    BOOL _continuousPlaying;
    BOOL _loggedEngineStart;
    BOOL _loggedEngineError;
    float _lastSentIntensity;
    float _lastSentSharpness;
    uint64_t _lastParamSentNs;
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

        _timedWakeSource = dispatch_source_create(DISPATCH_SOURCE_TYPE_DATA_OR, 0, 0, _hapticsQueue);
        dispatch_source_set_event_handler(_timedWakeSource, ^{
            [weakSelf armTimedPlaybackTimerOnQueue];
        });
        dispatch_resume(_timedWakeSource);
        gTimedWakeSourcePtr.store((__bridge void *)_timedWakeSource, std::memory_order_release);

        _timedPlaybackTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, _hapticsQueue);
        dispatch_source_set_timer(_timedPlaybackTimer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
        dispatch_source_set_event_handler(_timedPlaybackTimer, ^{
            [weakSelf handleTimedPlaybackTickOnQueue];
        });
        dispatch_resume(_timedPlaybackTimer);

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
    gTimedWakeSourcePtr.store(nullptr, std::memory_order_release);
    if (_signalSource != nil) dispatch_source_cancel(_signalSource);
    if (_timedWakeSource != nil) dispatch_source_cancel(_timedWakeSource);
    if (_timedPlaybackTimer != nil) dispatch_source_cancel(_timedPlaybackTimer);
    if (_idleTimer != nil) dispatch_source_cancel(_idleTimer);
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

static float YTKACEReadBandGainPreference(NSString *key, float fallback) {
    id stored = YTKACEPreferenceObject(key);
    float value = [stored respondsToSelector:@selector(floatValue)]
        ? [stored floatValue] : fallback;
    return YTKACEClampFloat(value, 0.0f, 2.0f);
}

- (void)refreshConfiguration {
    const BOOL enabled = YTKACEFeatureEnabled(YTKACEMusicHapticsEnabledKey);

    id storedIntensity = YTKACEPreferenceObject(YTKACEMusicHapticsIntensityKey);
    float intensity = [storedIntensity respondsToSelector:@selector(floatValue)]
        ? [storedIntensity floatValue] : 1.0f;
    intensity = YTKACEClampFloat(intensity, 0.1f, 2.0f);

    const float bassGain = YTKACEReadBandGainPreference(YTKACEMusicHapticsBassKey, 1.0f);
    const float kicksGain = YTKACEReadBandGainPreference(YTKACEMusicHapticsKicksKey, 1.0f);
    const float drumsGain = YTKACEReadBandGainPreference(YTKACEMusicHapticsDrumsKey, 0.8f);
    const float melodyGain = YTKACEReadBandGainPreference(YTKACEMusicHapticsMelodyKey, 0.8f);
    const float vocalsGain = YTKACEReadBandGainPreference(YTKACEMusicHapticsVocalsKey, 0.8f);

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
    gBassGain.store(bassGain, std::memory_order_relaxed);
    gKicksGain.store(kicksGain, std::memory_order_relaxed);
    gDrumsGain.store(drumsGain, std::memory_order_relaxed);
    gMelodyGain.store(melodyGain, std::memory_order_relaxed);
    gVocalsGain.store(vocalsGain, std::memory_order_relaxed);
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
    YTKACEMusicHapticsFlushSampleBufferQueue();
    dispatch_async(_hapticsQueue, ^{
        [self disarmTimedPlaybackTimerOnQueue];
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
        gRTBassEnergy.store(0.0f, std::memory_order_relaxed);
        gRTVocalEnergy.store(0.0f, std::memory_order_relaxed);
        gRTMelodyEnergy.store(0.0f, std::memory_order_relaxed);
        gRTDrumEnergy.store(0.0f, std::memory_order_relaxed);
        gRTPendingKick.store(0.0f, std::memory_order_relaxed);
        gRTPendingDrum.store(0.0f, std::memory_order_relaxed);
        gNeedsDSPReset.store(true, std::memory_order_relaxed);
        [self disarmTimedPlaybackTimerOnQueue];
        [self stopEngineOnQueue];
        YTKACEMusicHapticsFlushSampleBufferQueue();
    } else if (!wasActive) {
        gNeedsDSPReset.store(true, std::memory_order_relaxed);
        _loggedEngineError = NO;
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

- (void)armTimedPlaybackTimerOnQueue {
    if (_timedPlaybackTimer == nil || _timedPlaybackArmed) return;
    if (!gActiveProcessing.load(std::memory_order_relaxed)) return;
    _timedPlaybackArmed = YES;
    dispatch_source_set_timer(_timedPlaybackTimer,
                              dispatch_time(DISPATCH_TIME_NOW, (int64_t)(10 * NSEC_PER_MSEC)),
                              kDispatchThrottleNs,
                              4 * NSEC_PER_MSEC);
}

- (void)disarmTimedPlaybackTimerOnQueue {
    if (_timedPlaybackTimer == nil || !_timedPlaybackArmed) return;
    _timedPlaybackArmed = NO;
    dispatch_source_set_timer(_timedPlaybackTimer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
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
        CHHapticEngine *engine = [[CHHapticEngine alloc]
            initWithAudioSession:AVAudioSession.sharedInstance
                           error:&error];
        if (engine == nil) {
            error = nil;
            engine = [[CHHapticEngine alloc] initAndReturnError:&error];
        }
        if (engine == nil || error != nil) {
            _lastStartFailureNs = nowNs;
            if (!_loggedEngineError) {
                _loggedEngineError = YES;
                YTKACEDownloadLog(@"musichaptics", @"engine init failed: %@",
                                  error.localizedDescription);
            }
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
            if (!_loggedEngineError) {
                _loggedEngineError = YES;
                YTKACEDownloadLog(@"musichaptics", @"engine start failed: %@",
                                  error.localizedDescription);
            }
            return NO;
        }
        _engineRunning = YES;
        _lastStartFailureNs = 0;
        if (!_loggedEngineStart) {
            _loggedEngineStart = YES;
            YTKACEDownloadLog(@"musichaptics", @"CHHapticEngine started");
        }
        [self armIdleTimerOnQueue];
    }

    if (_continuousPlayer == nil) {
        CHHapticEventParameter *baseIntensity = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticIntensity value:1.0f];
        CHHapticEventParameter *baseSharpness = [[CHHapticEventParameter alloc]
            initWithParameterID:CHHapticEventParameterIDHapticSharpness value:0.0f];
        CHHapticEvent *event = [[CHHapticEvent alloc]
            initWithEventType:CHHapticEventTypeHapticContinuous
                   parameters:@[baseIntensity, baseSharpness]
                 relativeTime:0.0
                     duration:kContinuousPatternDuration];

        error = nil;
        CHHapticPattern *pattern = [[CHHapticPattern alloc]
            initWithEvents:@[event]
                parameters:@[]
                     error:&error];
        if (pattern == nil || error != nil) {
            if (!_loggedEngineError) {
                _loggedEngineError = YES;
                YTKACEDownloadLog(@"musichaptics", @"continuous pattern failed: %@",
                                  error.localizedDescription);
            }
            return NO;
        }

        error = nil;
        id<CHHapticAdvancedPatternPlayer> player =
            [_engine createAdvancedPlayerWithPattern:pattern error:&error];
        if (player == nil || error != nil) {
            if (!_loggedEngineError) {
                _loggedEngineError = YES;
                YTKACEDownloadLog(@"musichaptics", @"continuous player failed: %@",
                                  error.localizedDescription);
            }
            return NO;
        }
        player.loopEnabled = YES;
        player.loopEnd = kContinuousLoopEnd;
        _continuousPlayer = player;
        _continuousPlaying = NO;
    }

    if (!_continuousPlaying) {
        error = nil;
        if (![_continuousPlayer startAtTime:CHHapticTimeImmediate error:&error]) {
            _continuousPlaying = NO;
            _engineRunning = NO;
            _lastStartFailureNs = nowNs;
            if (!_loggedEngineError) {
                _loggedEngineError = YES;
                YTKACEDownloadLog(@"musichaptics", @"continuous start failed: %@",
                                  error.localizedDescription);
            }
            return NO;
        }
        _continuousPlaying = YES;
        _lastSentIntensity = -1.0f;
        _lastSentSharpness = -1.0f;
    }

    return YES;
}

- (void)sendContinuousIntensity:(float)intensity sharpness:(float)sharpness {
    if (_continuousPlayer == nil || !_continuousPlaying) return;

    intensity = YTKACEClampFloat(intensity, 0.0f, 1.0f);
    sharpness = YTKACEClampFloat(sharpness, 0.0f, 1.0f);

    const uint64_t nowNs = YTKACEMonotonicNowNs();
    const bool refreshDue = (nowNs >= _lastParamSentNs) &&
                            (nowNs - _lastParamSentNs >= kParamRefreshIntervalNs);
    if (!refreshDue &&
        fabsf(intensity - _lastSentIntensity) < 0.008f &&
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
        _lastParamSentNs = nowNs;
    } else if (error != nil) {
        _continuousPlaying = NO;
        _engineRunning = NO;
        _lastStartFailureNs = nowNs;
    }
}

- (void)playTransientWithIntensity:(float)intensity sharpness:(float)sharpness {
    if (_engine == nil || !_engineRunning) return;

    intensity = YTKACEClampFloat(intensity, 0.05f, 1.0f);
    sharpness = YTKACEClampFloat(sharpness, 0.1f, 1.0f);

    CHHapticEventParameter *intensityParam = [[CHHapticEventParameter alloc]
        initWithParameterID:CHHapticEventParameterIDHapticIntensity value:intensity];
    CHHapticEventParameter *sharpnessParam = [[CHHapticEventParameter alloc]
        initWithParameterID:CHHapticEventParameterIDHapticSharpness value:sharpness];
    CHHapticEvent *transientEvent = [[CHHapticEvent alloc]
        initWithEventType:CHHapticEventTypeHapticTransient
               parameters:@[intensityParam, sharpnessParam]
             relativeTime:0.0];

    NSError *error = nil;
    CHHapticPattern *pattern = [[CHHapticPattern alloc]
        initWithEvents:@[transientEvent] parameters:@[] error:&error];
    if (pattern == nil || error != nil) return;

    id<CHHapticPatternPlayer> transientPlayer =
        [_engine createPlayerWithPattern:pattern error:&error];
    if (transientPlayer == nil || error != nil) return;

    if ([transientPlayer startAtTime:CHHapticTimeImmediate error:&error]) {
        _lastTransientPlayer = transientPlayer;
    }
}

- (void)deliverMixedHaptic:(YTKACEMixedHaptic)mixed {
    if (mixed.intensity <= 0.005f && mixed.transientIntensity <= 0.0f) {
        if (_continuousPlaying && _lastSentIntensity > 0.0f) {
            [self sendContinuousIntensity:0.0f sharpness:0.0f];
        }
        return;
    }

    if (![self ensureEngineAndContinuousPlayerOnQueue]) {
        return;
    }

    [self sendContinuousIntensity:mixed.intensity sharpness:mixed.sharpness];

    if (mixed.transientIntensity > 0.0f) {
        [self playTransientWithIntensity:mixed.transientIntensity
                               sharpness:mixed.transientSharpness];
    }
}

- (void)handleAudioSignalOnQueue {
    if (!gActiveProcessing.load(std::memory_order_relaxed)) {
        return;
    }

    if (!gLoggedRealtimeSource.exchange(true, std::memory_order_relaxed)) {
        YTKACEDownloadLog(@"musichaptics", @"audio source=realtime-pcm");
    }

    YTKACEBandEnergies bands{};
    bands.bass = gRTBassEnergy.load(std::memory_order_relaxed);
    bands.vocals = gRTVocalEnergy.load(std::memory_order_relaxed);
    bands.melody = gRTMelodyEnergy.load(std::memory_order_relaxed);
    bands.drumBody = gRTDrumEnergy.load(std::memory_order_relaxed);
    bands.kickTransient = gRTPendingKick.exchange(0.0f, std::memory_order_acq_rel);
    bands.drumTransient = gRTPendingDrum.exchange(0.0f, std::memory_order_acq_rel);

    [self deliverMixedHaptic:YTKACEMixBandEnergiesLive(bands)];
}

- (void)handleTimedPlaybackTickOnQueue {
    if (!gActiveProcessing.load(std::memory_order_relaxed)) {
        [self disarmTimedPlaybackTimerOnQueue];
        return;
    }

    const uint64_t nowNs = YTKACEMonotonicNowNs();
    const uint64_t lastRealtime = gLastRealtimeAudioNs.load(std::memory_order_relaxed);
    if (nowNs >= lastRealtime && (nowNs - lastRealtime) < kRealtimePriorityWindowNs) {
        return;
    }

    CMTimebaseRef tb = nullptr;
    bool ringEmpty = false;
    os_unfair_lock_lock(&gTimedRingLock);
    if (gActiveTimebase != nullptr) {
        CFRetain(gActiveTimebase);
        tb = gActiveTimebase;
    }
    ringEmpty = gTimedFrames.empty();
    os_unfair_lock_unlock(&gTimedRingLock);

    if (tb == nullptr) {
        if (ringEmpty) {
            [self disarmTimedPlaybackTimerOnQueue];
        }
        return;
    }

    const double rate = CMTimebaseGetRate(tb);
    const CMTime nowCM = CMTimebaseGetTime(tb);
    CFRelease(tb);

    if (rate <= 0.01 || !CMTIME_IS_NUMERIC(nowCM)) {
        if (_continuousPlaying && _lastSentIntensity > 0.0f) {
            [self sendContinuousIntensity:0.0f sharpness:0.0f];
        }
        if (ringEmpty) {
            [self disarmTimedPlaybackTimerOnQueue];
        }
        return;
    }

    // 15 ms lead compensates for Taptic Engine spin-up latency.
    const double targetPts = CMTimeGetSeconds(nowCM) + 0.015;
    bool matched = false;
    YTKACEBandEnergies merged{};

    os_unfair_lock_lock(&gTimedRingLock);
    while (!gTimedFrames.empty() && gTimedFrames.front().ptsSec < targetPts - 0.12) {
        gTimedFrames.pop_front();
    }
    while (!gTimedFrames.empty() && gTimedFrames.front().ptsSec <= targetPts + 0.020) {
        const YTKACETimedHapticFrame f = gTimedFrames.front();
        gTimedFrames.pop_front();
        matched = true;
        merged.bass = f.bands.bass;
        merged.vocals = f.bands.vocals;
        merged.melody = f.bands.melody;
        merged.drumBody = f.bands.drumBody;
        if (f.bands.kickTransient > merged.kickTransient) {
            merged.kickTransient = f.bands.kickTransient;
        }
        if (f.bands.drumTransient > merged.drumTransient) {
            merged.drumTransient = f.bands.drumTransient;
        }
    }
    ringEmpty = gTimedFrames.empty();
    os_unfair_lock_unlock(&gTimedRingLock);

    if (matched) {
        const YTKACEMixedHaptic mixed = YTKACEMixBandEnergiesLive(merged);
        gLastAudioTimeNs.store(nowNs, std::memory_order_relaxed);

        const uint32_t hits = gTimedHitCount.fetch_add(1, std::memory_order_relaxed) + 1;
        YTKACEAtomicMaxFloat(gPeakObservedIntensity, mixed.intensity);
        if (mixed.transientIntensity > 0.0f) {
            gKickCount.fetch_add(1, std::memory_order_relaxed);
        }
        if (hits == 100 && !gLoggedActiveStats.exchange(true, std::memory_order_relaxed)) {
            YTKACEDownloadLog(@"musichaptics",
                              @"active decoded=%u hits=%u transients=%u peak=%.2f",
                              gDecodedSampleBuffers.load(std::memory_order_relaxed),
                              hits,
                              gKickCount.load(std::memory_order_relaxed),
                              gPeakObservedIntensity.load(std::memory_order_relaxed));
        }
        [self deliverMixedHaptic:mixed];
    } else if (ringEmpty) {
        const uint64_t lastAudioNs = gLastAudioTimeNs.load(std::memory_order_relaxed);
        if (nowNs > lastAudioNs && (nowNs - lastAudioNs) >= kIdleShutdownDelayNs) {
            [self disarmTimedPlaybackTimerOnQueue];
        }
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

YTKACEMusicHapticsPreset YTKACECurrentMusicHapticsPreset(void) {
    id stored = YTKACEPreferenceObject(YTKACEMusicHapticsPresetKey);
    NSInteger value = [stored respondsToSelector:@selector(integerValue)]
        ? [stored integerValue] : YTKACEMusicHapticsPresetFullMusic;
    if (value < YTKACEMusicHapticsPresetFullMusic || value > YTKACEMusicHapticsPresetCustom) {
        return YTKACEMusicHapticsPresetFullMusic;
    }
    return (YTKACEMusicHapticsPreset)value;
}

NSString *YTKACEMusicHapticsPresetName(YTKACEMusicHapticsPreset preset) {
    switch (preset) {
        case YTKACEMusicHapticsPresetFullMusic:    return @"Full Music";
        case YTKACEMusicHapticsPresetBassOnly:     return @"Bass & Kicks Only";
        case YTKACEMusicHapticsPresetVocalsMelody: return @"Vocals & Melody";
        case YTKACEMusicHapticsPresetClubHeavy:    return @"Club / Heavy";
        case YTKACEMusicHapticsPresetSubtle:       return @"Subtle";
        case YTKACEMusicHapticsPresetCustom:       return @"Custom";
    }
    return @"Full Music";
}

void YTKACEApplyMusicHapticsPreset(YTKACEMusicHapticsPreset preset) {
    NSUserDefaults *defaults = NSUserDefaults.standardUserDefaults;
    if (preset == YTKACEMusicHapticsPresetCustom) {
        YTKACESetPreferenceObject(YTKACEMusicHapticsPresetKey, @(YTKACEMusicHapticsPresetCustom));
        return;
    }

    double intensity = 1.0;
    double bass = 1.0;
    double kicks = 1.0;
    double drums = 0.8;
    double melody = 0.8;
    double vocals = 0.8;
    NSInteger cutoff = 120;
    BOOL kickBoost = YES;

    switch (preset) {
        case YTKACEMusicHapticsPresetFullMusic:
            intensity = 1.0; bass = 1.0; kicks = 1.0; drums = 0.8; melody = 0.8; vocals = 0.8;
            cutoff = 120; kickBoost = YES;
            break;
        case YTKACEMusicHapticsPresetBassOnly:
            intensity = 1.2; bass = 1.4; kicks = 1.3; drums = 0.0; melody = 0.0; vocals = 0.0;
            cutoff = 120; kickBoost = YES;
            break;
        case YTKACEMusicHapticsPresetVocalsMelody:
            intensity = 1.1; bass = 0.5; kicks = 0.5; drums = 0.6; melody = 1.4; vocals = 1.4;
            cutoff = 120; kickBoost = YES;
            break;
        case YTKACEMusicHapticsPresetClubHeavy:
            intensity = 1.6; bass = 1.8; kicks = 1.8; drums = 1.1; melody = 0.6; vocals = 0.5;
            cutoff = 250; kickBoost = YES;
            break;
        case YTKACEMusicHapticsPresetSubtle:
            intensity = 0.5; bass = 0.8; kicks = 0.7; drums = 0.5; melody = 0.6; vocals = 0.6;
            cutoff = 120; kickBoost = YES;
            break;
        case YTKACEMusicHapticsPresetCustom:
            break;
    }

    [defaults setObject:@(intensity) forKey:YTKACEMusicHapticsIntensityKey];
    [defaults setObject:@(bass) forKey:YTKACEMusicHapticsBassKey];
    [defaults setObject:@(kicks) forKey:YTKACEMusicHapticsKicksKey];
    [defaults setObject:@(drums) forKey:YTKACEMusicHapticsDrumsKey];
    [defaults setObject:@(melody) forKey:YTKACEMusicHapticsMelodyKey];
    [defaults setObject:@(vocals) forKey:YTKACEMusicHapticsVocalsKey];
    [defaults setObject:@(cutoff) forKey:YTKACEMusicHapticsCutoffKey];
    [defaults setBool:kickBoost forKey:YTKACEMusicHapticsKickBoostKey];
    // Post preference change via YTKACESetPreferenceObject so manager & UI update immediately.
    YTKACESetPreferenceObject(YTKACEMusicHapticsPresetKey, @(preset));
}
