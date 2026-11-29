#import <Foundation/Foundation.h>
#import <AudioToolbox/AudioToolbox.h>

NS_ASSUME_NONNULL_BEGIN

@interface YTKACEMusicHapticsManager : NSObject

+ (instancetype)sharedManager;

@property(nonatomic, readonly) BOOL supportsHaptics;
@property(nonatomic, readonly, getter=isActive) BOOL active;

- (void)refreshConfiguration;
- (void)stopImmediately;

@end

/// Lock-free check safe to call on the real-time CoreAudio render thread.
FOUNDATION_EXPORT BOOL YTKACEMusicHapticsShouldProcessAudio(void);

/// Non-destructive, real-time-safe PCM audio analysis entry point.
/// Performs zero allocations, zero Obj-C messaging, and zero blocking locks.
FOUNDATION_EXPORT void YTKACEMusicHapticsProcessAudioBuffer(
    const AudioBufferList *bufferList,
    UInt32 frameCount,
    const AudioStreamBasicDescription * _Nullable format
);

NS_ASSUME_NONNULL_END
