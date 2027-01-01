#import <Foundation/Foundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, YTKACEMusicHapticsPreset) {
    YTKACEMusicHapticsPresetFullMusic = 0,
    YTKACEMusicHapticsPresetBassOnly = 1,
    YTKACEMusicHapticsPresetVocalsMelody = 2,
    YTKACEMusicHapticsPresetClubHeavy = 3,
    YTKACEMusicHapticsPresetSubtle = 4,
    YTKACEMusicHapticsPresetCustom = 5,
};

FOUNDATION_EXPORT YTKACEMusicHapticsPreset YTKACECurrentMusicHapticsPreset(void);
FOUNDATION_EXPORT void YTKACEApplyMusicHapticsPreset(YTKACEMusicHapticsPreset preset);
FOUNDATION_EXPORT NSString *YTKACEMusicHapticsPresetName(YTKACEMusicHapticsPreset preset);

@interface YTKACEMusicHapticsManager : NSObject

+ (instancetype)sharedManager;

@property(nonatomic, readonly) BOOL supportsHaptics;
@property(nonatomic, readonly, getter=isActive) BOOL active;

- (void)refreshConfiguration;
- (void)stopImmediately;

@end

/// Lock-free check safe to call on the real-time CoreAudio render thread.
FOUNDATION_EXPORT BOOL YTKACEMusicHapticsShouldProcessAudio(void);

/// Non-destructive, real-time-safe PCM audio analysis entry point (AudioUnit / AVAudioEngine / MTAudioProcessingTap).
/// Performs zero allocations, zero Obj-C messaging, and zero blocking locks.
FOUNDATION_EXPORT void YTKACEMusicHapticsProcessAudioBuffer(
    const AudioBufferList *bufferList,
    UInt32 frameCount,
    const AudioStreamBasicDescription * _Nullable format
);

/// Non-destructive entry point for AVSampleBufferAudioRenderer (handles both Linear PCM and compressed AAC/Opus).
/// Retains sampleBuffer and decodes asynchronously on a background queue, synchronized to timebase.
FOUNDATION_EXPORT void YTKACEMusicHapticsProcessSampleBuffer(
    CMSampleBufferRef sampleBuffer,
    CMTimebaseRef _Nullable timebase
);

/// Flushes queued timed haptic frames when AVSampleBufferAudioRenderer flushes (seek / video switch).
FOUNDATION_EXPORT void YTKACEMusicHapticsFlushSampleBufferQueue(void);

NS_ASSUME_NONNULL_END
