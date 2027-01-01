#import "../../YTKACE.h"
#import "../../Runtime/Hooking.h"
#import "../../Runtime/Localization.h"
#import "../../Runtime/Preferences.h"
#import "../../UI/Assets.h"
#import "../../UI/Notice.h"
#import "../../UI/OverlayButtonHost.h"
#import "../Downloads/DownloadLog.h"
#import "MusicHapticsManager.h"

#import <AudioToolbox/AudioToolbox.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <MediaToolbox/MediaToolbox.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
#import <mach-o/nlist.h>
#import <mach/mach.h>
#import <objc/runtime.h>
#import <os/lock.h>

#import <atomic>
#import <stdint.h>
#import <stdlib.h>
#import <string.h>
#import <time.h>

namespace {

constexpr size_t kMaxTrackedAudioUnits = 16;
constexpr uint64_t kOutputNotifyFreshWindowNs = 100000000ULL; // 100 ms deduplication window

static inline uint64_t YTKACEHooksNowNs(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

struct YTKACEAudioUnitSlot {
    std::atomic<uint32_t> seq{0}; // seqlock: even = consistent, odd = writer active
    AudioUnit unit = nullptr;
    AudioStreamBasicDescription asbd{};
    bool hasFormat = false;
    bool notifyAttached = false;
    uint64_t lastUsedSeq = 0;
};

os_unfair_lock gUnitTableLock = OS_UNFAIR_LOCK_INIT;
YTKACEAudioUnitSlot gUnitSlots[kMaxTrackedAudioUnits];
uint64_t gUnitUseCounter = 0;

// Updated on the real-time audio thread whenever our output-unit render notify
// processes a valid buffer, preventing duplicate analysis in fallback hooks.
std::atomic<uint64_t> gLastOutputNotifyNs{0};
std::atomic<uint32_t> gReboundSymbolCount{0};

const void *gSelfImageHeader = nullptr;

static bool YTKACEQueryUnitStreamFormat(AudioUnit unit, AudioStreamBasicDescription *outASBD) {
    if (unit == nullptr || outASBD == nullptr) return false;

    AudioStreamBasicDescription asbd{};
    UInt32 size = sizeof(asbd);
    // RemoteIO output bus 0 uses Input scope for the format fed into the hardware speaker.
    OSStatus status = AudioUnitGetProperty(unit,
                                           kAudioUnitProperty_StreamFormat,
                                           kAudioUnitScope_Input,
                                           0,
                                           &asbd,
                                           &size);
    if (status == noErr && asbd.mSampleRate >= 8000.0 && asbd.mBitsPerChannel > 0) {
        *outASBD = asbd;
        return true;
    }

    memset(&asbd, 0, sizeof(asbd));
    size = sizeof(asbd);
    status = AudioUnitGetProperty(unit,
                                  kAudioUnitProperty_StreamFormat,
                                  kAudioUnitScope_Output,
                                  0,
                                  &asbd,
                                  &size);
    if (status == noErr && asbd.mSampleRate >= 8000.0 && asbd.mBitsPerChannel > 0) {
        *outASBD = asbd;
        return true;
    }

    return false;
}

static bool YTKACEReadSlotSnapshot(size_t index,
                                   AudioUnit *outUnit,
                                   AudioStreamBasicDescription *outASBD,
                                   bool *outHasFormat) {
    if (index >= kMaxTrackedAudioUnits) return false;
    YTKACEAudioUnitSlot &slot = gUnitSlots[index];

    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint32_t s1 = slot.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) return false;

        AudioUnit u = slot.unit;
        AudioStreamBasicDescription asbd = slot.asbd;
        bool hasFmt = slot.hasFormat;

        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t s2 = slot.seq.load(std::memory_order_relaxed);
        if (s1 == s2) {
            if (outUnit != nullptr) *outUnit = u;
            if (outASBD != nullptr) *outASBD = asbd;
            if (outHasFormat != nullptr) *outHasFormat = hasFmt;
            return true;
        }
    }
    return false;
}

static OSStatus YTKACEMusicHapticsRenderNotify(void *inRefCon,
                                               AudioUnitRenderActionFlags *ioActionFlags,
                                               const AudioTimeStamp *inTimeStamp,
                                               UInt32 inBusNumber,
                                               UInt32 inNumberFrames,
                                               AudioBufferList *ioData) {
    (void)inTimeStamp;
    if (ioActionFlags == nullptr ||
        (*ioActionFlags & kAudioUnitRenderAction_PostRender) == 0 ||
        (*ioActionFlags & kAudioUnitRenderAction_OutputIsSilence) != 0 ||
        inBusNumber != 0 ||
        ioData == nullptr ||
        inNumberFrames == 0) {
        return noErr;
    }

    if (!YTKACEMusicHapticsShouldProcessAudio()) {
        return noErr;
    }

    const size_t slotIndex = static_cast<size_t>(reinterpret_cast<uintptr_t>(inRefCon));
    AudioStreamBasicDescription asbd{};
    bool hasFormat = false;
    if (YTKACEReadSlotSnapshot(slotIndex, nullptr, &asbd, &hasFormat)) {
        gLastOutputNotifyNs.store(YTKACEHooksNowNs(), std::memory_order_relaxed);
        YTKACEMusicHapticsProcessAudioBuffer(ioData, inNumberFrames, hasFormat ? &asbd : nullptr);
    }
    return noErr;
}

static size_t YTKACEFindOrAllocateSlotLocked(AudioUnit unit,
                                             AudioUnit *outEvictedUnit,
                                             size_t *outEvictedSlot) {
    if (outEvictedUnit != nullptr) *outEvictedUnit = nullptr;
    if (outEvictedSlot != nullptr) *outEvictedSlot = 0;

    size_t freeIndex = kMaxTrackedAudioUnits;
    size_t oldestIndex = 0;
    uint64_t oldestUse = UINT64_MAX;

    for (size_t i = 0; i < kMaxTrackedAudioUnits; ++i) {
        if (gUnitSlots[i].unit == unit) {
            gUnitSlots[i].lastUsedSeq = ++gUnitUseCounter;
            return i;
        }
        if (gUnitSlots[i].unit == nullptr && freeIndex == kMaxTrackedAudioUnits) {
            freeIndex = i;
        }
        if (gUnitSlots[i].lastUsedSeq < oldestUse) {
            oldestUse = gUnitSlots[i].lastUsedSeq;
            oldestIndex = i;
        }
    }

    const size_t target = freeIndex < kMaxTrackedAudioUnits ? freeIndex : oldestIndex;
    YTKACEAudioUnitSlot &slot = gUnitSlots[target];
    if (slot.unit != nullptr && slot.notifyAttached) {
        if (outEvictedUnit != nullptr) *outEvictedUnit = slot.unit;
        if (outEvictedSlot != nullptr) *outEvictedSlot = target;
    }

    const uint32_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot.unit = unit;
    memset(&slot.asbd, 0, sizeof(slot.asbd));
    slot.hasFormat = false;
    slot.notifyAttached = false;
    slot.lastUsedSeq = ++gUnitUseCounter;
    slot.seq.store(s + 2u, std::memory_order_release);
    return target;
}

static void YTKACETrackAndAttachOutputUnit(AudioUnit unit) {
    if (unit == nullptr) return;

    AudioStreamBasicDescription queriedASBD{};
    const bool gotFormat = YTKACEQueryUnitStreamFormat(unit, &queriedASBD);

    bool needAttach = false;
    size_t slotIndex = 0;
    AudioUnit evictedUnit = nullptr;
    size_t evictedSlot = 0;

    os_unfair_lock_lock(&gUnitTableLock);
    slotIndex = YTKACEFindOrAllocateSlotLocked(unit, &evictedUnit, &evictedSlot);
    YTKACEAudioUnitSlot &slot = gUnitSlots[slotIndex];

    const uint32_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    if (gotFormat) {
        slot.asbd = queriedASBD;
        slot.hasFormat = true;
    }
    needAttach = !slot.notifyAttached;
    if (needAttach) {
        slot.notifyAttached = true;
    }
    slot.seq.store(s + 2u, std::memory_order_release);
    os_unfair_lock_unlock(&gUnitTableLock);

    if (evictedUnit != nullptr) {
        AudioUnitRemoveRenderNotify(
            evictedUnit,
            YTKACEMusicHapticsRenderNotify,
            reinterpret_cast<void *>(static_cast<uintptr_t>(evictedSlot)));
    }

    if (needAttach) {
        OSStatus status = AudioUnitAddRenderNotify(
            unit,
            YTKACEMusicHapticsRenderNotify,
            reinterpret_cast<void *>(static_cast<uintptr_t>(slotIndex)));
        if (status != noErr) {
            os_unfair_lock_lock(&gUnitTableLock);
            if (gUnitSlots[slotIndex].unit == unit) {
                gUnitSlots[slotIndex].notifyAttached = false;
            }
            os_unfair_lock_unlock(&gUnitTableLock);
        }
    }
}

static void YTKACEUpdateTrackedUnitFormat(AudioUnit unit,
                                          const AudioStreamBasicDescription &asbd) {
    if (unit == nullptr || asbd.mSampleRate < 8000.0) return;

    AudioUnit evictedUnit = nullptr;
    size_t evictedSlot = 0;

    os_unfair_lock_lock(&gUnitTableLock);
    const size_t slotIndex = YTKACEFindOrAllocateSlotLocked(unit, &evictedUnit, &evictedSlot);
    YTKACEAudioUnitSlot &slot = gUnitSlots[slotIndex];
    const uint32_t s = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    slot.asbd = asbd;
    slot.hasFormat = true;
    slot.seq.store(s + 2u, std::memory_order_release);
    os_unfair_lock_unlock(&gUnitTableLock);

    if (evictedUnit != nullptr) {
        AudioUnitRemoveRenderNotify(
            evictedUnit,
            YTKACEMusicHapticsRenderNotify,
            reinterpret_cast<void *>(static_cast<uintptr_t>(evictedSlot)));
    }
}

static void YTKACEUntrackAudioUnit(AudioUnit unit) {
    if (unit == nullptr) return;

    bool shouldRemoveNotify = false;
    size_t removedIndex = 0;

    os_unfair_lock_lock(&gUnitTableLock);
    for (size_t i = 0; i < kMaxTrackedAudioUnits; ++i) {
        if (gUnitSlots[i].unit == unit) {
            YTKACEAudioUnitSlot &slot = gUnitSlots[i];
            shouldRemoveNotify = slot.notifyAttached;
            removedIndex = i;
            const uint32_t s = slot.seq.load(std::memory_order_relaxed);
            slot.seq.store(s + 1u, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            slot.unit = nullptr;
            slot.hasFormat = false;
            slot.notifyAttached = false;
            memset(&slot.asbd, 0, sizeof(slot.asbd));
            slot.seq.store(s + 2u, std::memory_order_release);
            break;
        }
    }
    os_unfair_lock_unlock(&gUnitTableLock);

    if (shouldRemoveNotify) {
        AudioUnitRemoveRenderNotify(
            unit,
            YTKACEMusicHapticsRenderNotify,
            reinterpret_cast<void *>(static_cast<uintptr_t>(removedIndex)));
    }
}

static bool YTKACELookupTrackedUnitFormatLockFree(AudioUnit unit,
                                                  AudioStreamBasicDescription *outASBD) {
    if (unit == nullptr || outASBD == nullptr) return false;
    for (size_t i = 0; i < kMaxTrackedAudioUnits; ++i) {
        AudioUnit slotUnit = nullptr;
        AudioStreamBasicDescription asbd{};
        bool hasFormat = false;
        if (YTKACEReadSlotSnapshot(i, &slotUnit, &asbd, &hasFormat) &&
            slotUnit == unit &&
            hasFormat) {
            *outASBD = asbd;
            return true;
        }
    }
    return false;
}

#pragma mark - AudioToolbox Rebound Functions

static OSStatus YTKACEHookedAudioOutputUnitStart(AudioUnit ci) {
    if (ci != nullptr) {
        YTKACETrackAndAttachOutputUnit(ci);
    }
    return AudioOutputUnitStart(ci);
}

static OSStatus YTKACEHookedAudioUnitSetProperty(AudioUnit inUnit,
                                                 AudioUnitPropertyID inID,
                                                 AudioUnitScope inScope,
                                                 AudioUnitElement inElement,
                                                 const void *inData,
                                                 UInt32 inDataSize) {
    OSStatus status = AudioUnitSetProperty(inUnit, inID, inScope, inElement, inData, inDataSize);
    if (status == noErr && inUnit != nullptr) {
        if (inID == kAudioUnitProperty_StreamFormat &&
            inData != nullptr &&
            inDataSize >= sizeof(AudioStreamBasicDescription) &&
            inElement == 0 &&
            (inScope == kAudioUnitScope_Input || inScope == kAudioUnitScope_Output)) {
            AudioStreamBasicDescription asbd{};
            memcpy(&asbd, inData, sizeof(asbd));
            YTKACEUpdateTrackedUnitFormat(inUnit, asbd);
        } else if (inID == kAudioUnitProperty_SetRenderCallback &&
                   inScope == kAudioUnitScope_Input &&
                   inElement == 0) {
            YTKACETrackAndAttachOutputUnit(inUnit);
        }
    }
    return status;
}

static OSStatus YTKACEHookedAudioUnitRender(AudioUnit inUnit,
                                            AudioUnitRenderActionFlags *ioActionFlags,
                                            const AudioTimeStamp *inTimeStamp,
                                            UInt32 inOutputBusNumber,
                                            UInt32 inNumberFrames,
                                            AudioBufferList *ioData) {
    OSStatus status = AudioUnitRender(inUnit,
                                      ioActionFlags,
                                      inTimeStamp,
                                      inOutputBusNumber,
                                      inNumberFrames,
                                      ioData);
    if (status != noErr ||
        !YTKACEMusicHapticsShouldProcessAudio() ||
        ioData == nullptr ||
        inNumberFrames == 0 ||
        inOutputBusNumber != 0) {
        return status;
    }
    if (ioActionFlags != nullptr && (*ioActionFlags & kAudioUnitRenderAction_OutputIsSilence) != 0) {
        return status;
    }

    // Skip fallback processing when an output unit render notify is actively firing.
    const uint64_t nowNs = YTKACEHooksNowNs();
    const uint64_t lastNotifyNs = gLastOutputNotifyNs.load(std::memory_order_relaxed);
    if (nowNs >= lastNotifyNs && (nowNs - lastNotifyNs) < kOutputNotifyFreshWindowNs) {
        return status;
    }

    AudioStreamBasicDescription asbd{};
    const bool hasFormat = YTKACELookupTrackedUnitFormatLockFree(inUnit, &asbd);
    YTKACEMusicHapticsProcessAudioBuffer(ioData, inNumberFrames, hasFormat ? &asbd : nullptr);
    return status;
}

static OSStatus YTKACEHookedAudioComponentInstanceDispose(AudioComponentInstance inInstance) {
    if (inInstance != nullptr) {
        YTKACEUntrackAudioUnit(inInstance);
    }
    return AudioComponentInstanceDispose(inInstance);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static OSStatus YTKACEHookedAUGraphStart(AUGraph inGraph) {
    if (inGraph != nullptr) {
        UInt32 nodeCount = 0;
        if (AUGraphGetNodeCount(inGraph, &nodeCount) == noErr) {
            AudioUnit outputUnit = nullptr;
            AudioUnit mixerUnit = nullptr;
            for (UInt32 i = 0; i < nodeCount; ++i) {
                AUNode node = 0;
                if (AUGraphGetIndNode(inGraph, i, &node) != noErr) continue;
                AudioComponentDescription desc{};
                AudioUnit unit = nullptr;
                if (AUGraphNodeInfo(inGraph, node, &desc, &unit) != noErr || unit == nullptr) {
                    continue;
                }
                if (desc.componentType == kAudioUnitType_Output) {
                    outputUnit = unit;
                    break;
                }
                if (desc.componentType == kAudioUnitType_Mixer && mixerUnit == nullptr) {
                    mixerUnit = unit;
                }
            }
            AudioUnit target = outputUnit != nullptr ? outputUnit : mixerUnit;
            if (target != nullptr) {
                YTKACETrackAndAttachOutputUnit(target);
            }
        }
    }
    return AUGraphStart(inGraph);
}
#pragma clang diagnostic pop

#pragma mark - Clean-Room 64-bit Mach-O Symbol Rebinder (Chained-Fixups & Indirect Symtab)

struct YTKACESymbolRebinding {
    const char *name;
    const void *original;
    void *replacement;
};

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
static const YTKACESymbolRebinding *YTKACEAudioSymbolRebindings(size_t *outCount) {
    static const YTKACESymbolRebinding kRebindings[] = {
        {"AudioOutputUnitStart",
         reinterpret_cast<const void *>(&AudioOutputUnitStart),
         reinterpret_cast<void *>(&YTKACEHookedAudioOutputUnitStart)},
        {"AudioUnitRender",
         reinterpret_cast<const void *>(&AudioUnitRender),
         reinterpret_cast<void *>(&YTKACEHookedAudioUnitRender)},
        {"AudioUnitSetProperty",
         reinterpret_cast<const void *>(&AudioUnitSetProperty),
         reinterpret_cast<void *>(&YTKACEHookedAudioUnitSetProperty)},
        {"AudioComponentInstanceDispose",
         reinterpret_cast<const void *>(&AudioComponentInstanceDispose),
         reinterpret_cast<void *>(&YTKACEHookedAudioComponentInstanceDispose)},
        {"AUGraphStart",
         reinterpret_cast<const void *>(&AUGraphStart),
         reinterpret_cast<void *>(&YTKACEHookedAUGraphStart)},
    };
    if (outCount != nullptr) {
        *outCount = sizeof(kRebindings) / sizeof(kRebindings[0]);
    }
    return kRebindings;
}
#pragma clang diagnostic pop

static bool YTKACEPatchBindingSlot(void **slotPtr, void *replacement, bool readOnlySegment) {
    if (slotPtr == nullptr || *slotPtr == replacement) return false;

    const vm_address_t pageAddr =
        reinterpret_cast<vm_address_t>(slotPtr) & ~(static_cast<vm_address_t>(vm_page_size) - 1);
    bool changedProtection = false;
    if (readOnlySegment) {
        kern_return_t kr = vm_protect(mach_task_self(),
                                      pageAddr,
                                      vm_page_size,
                                      FALSE,
                                      VM_PROT_READ | VM_PROT_WRITE);
        if (kr != KERN_SUCCESS) {
            kr = vm_protect(mach_task_self(),
                            pageAddr,
                            vm_page_size,
                            FALSE,
                            VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY);
        }
        if (kr != KERN_SUCCESS) {
            return false;
        }
        changedProtection = true;
    }

    *slotPtr = replacement;

    if (changedProtection) {
        vm_protect(mach_task_self(), pageAddr, vm_page_size, FALSE, VM_PROT_READ);
    }
    return true;
}

static void YTKACERebindSymbolSection(const struct section_64 *section,
                                      bool readOnlySegment,
                                      intptr_t slide,
                                      const struct nlist_64 *symtab,
                                      uint32_t nsyms,
                                      const char *strtab,
                                      uint32_t strsize,
                                      const uint32_t *indirectSymtab,
                                      uint32_t nindirectsyms) {
    const uint64_t count = section->size / sizeof(void *);
    if (count == 0) return;

    void **bindings = reinterpret_cast<void **>(static_cast<uintptr_t>(slide) + section->addr);
    size_t rebindingCount = 0;
    const YTKACESymbolRebinding *rebindings = YTKACEAudioSymbolRebindings(&rebindingCount);

    const bool hasIndirect = (symtab != nullptr &&
                              strtab != nullptr &&
                              indirectSymtab != nullptr &&
                              section->reserved1 < nindirectsyms);
    const uint32_t indirectOffset = section->reserved1;
    const uint64_t indirectCount = hasIndirect
        ? static_cast<uint64_t>(nindirectsyms - indirectOffset) : 0;

    for (uint64_t i = 0; i < count; ++i) {
        void *currentValue = bindings[i];
        bool patched = false;

        // Pass 1: Direct pointer match — works on iOS 15+ LC_DYLD_CHAINED_FIXUPS binaries
        // even when LC_DYSYMTAB indirect symbol entries are stripped or empty.
        for (size_t r = 0; r < rebindingCount; ++r) {
            if (currentValue == rebindings[r].original) {
                if (YTKACEPatchBindingSlot(&bindings[i], rebindings[r].replacement, readOnlySegment)) {
                    gReboundSymbolCount.fetch_add(1, std::memory_order_relaxed);
                }
                patched = true;
                break;
            }
        }
        if (patched || !hasIndirect || i >= indirectCount) {
            continue;
        }

        // Pass 2: Classic indirect symbol table lookup (handles unresolved lazy stubs).
        const uint32_t symIndex = indirectSymtab[indirectOffset + i];
        if (symIndex == INDIRECT_SYMBOL_ABS ||
            symIndex == INDIRECT_SYMBOL_LOCAL ||
            symIndex == (INDIRECT_SYMBOL_LOCAL | INDIRECT_SYMBOL_ABS) ||
            symIndex >= nsyms) {
            continue;
        }

        const uint32_t strOffset = symtab[symIndex].n_un.n_strx;
        if (strOffset == 0 || strOffset >= strsize) {
            continue;
        }

        const char *symbolName = strtab + strOffset;
        if (symbolName[0] != '_') {
            continue;
        }
        const char *unprefixed = symbolName + 1;

        for (size_t r = 0; r < rebindingCount; ++r) {
            if (strcmp(unprefixed, rebindings[r].name) == 0) {
                if (YTKACEPatchBindingSlot(&bindings[i], rebindings[r].replacement, readOnlySegment)) {
                    gReboundSymbolCount.fetch_add(1, std::memory_order_relaxed);
                }
                break;
            }
        }
    }
}

static void YTKACERebindImageCallback(const struct mach_header *header, intptr_t slide) {
    if (header == nullptr || header->magic != MH_MAGIC_64) return;
    if (header == gSelfImageHeader) return;
    if (header->filetype != MH_EXECUTE && header->filetype != MH_DYLIB) return;

    Dl_info imageInfo{};
    if (dladdr(header, &imageInfo) != 0 && imageInfo.dli_fname != nullptr) {
        const char *path = imageInfo.dli_fname;
        if (strncmp(path, "/System/", 8) == 0 ||
            strncmp(path, "/usr/lib/", 9) == 0 ||
            strncmp(path, "/Developer/", 11) == 0 ||
            strncmp(path, "/Library/Developer/", 19) == 0) {
            return;
        }
    }

    const struct mach_header_64 *header64 = reinterpret_cast<const struct mach_header_64 *>(header);
    uintptr_t cursor = reinterpret_cast<uintptr_t>(header64) + sizeof(struct mach_header_64);

    const struct segment_command_64 *linkeditSeg = nullptr;
    const struct symtab_command *symtabCmd = nullptr;
    const struct dysymtab_command *dysymtabCmd = nullptr;

    struct YTKACEPointerSection {
        const struct section_64 *section;
        bool readOnly;
    };
    YTKACEPointerSection pointerSections[16];
    size_t pointerSectionCount = 0;

    for (uint32_t i = 0; i < header64->ncmds; ++i) {
        const struct load_command *cmd = reinterpret_cast<const struct load_command *>(cursor);
        if (cmd->cmdsize == 0) break;

        if (cmd->cmd == LC_SEGMENT_64) {
            const struct segment_command_64 *seg =
                reinterpret_cast<const struct segment_command_64 *>(cmd);
            if (strcmp(seg->segname, SEG_LINKEDIT) == 0) {
                linkeditSeg = seg;
            } else if (strcmp(seg->segname, "__AUTH_CONST") != 0) {
                const bool readOnly = (strcmp(seg->segname, "__DATA_CONST") == 0) ||
                                      ((seg->initprot & VM_PROT_WRITE) == 0);
                const struct section_64 *sections =
                    reinterpret_cast<const struct section_64 *>(cursor + sizeof(struct segment_command_64));
                for (uint32_t s = 0; s < seg->nsects; ++s) {
                    const uint32_t type = sections[s].flags & SECTION_TYPE;
                    if ((type == S_LAZY_SYMBOL_POINTERS || type == S_NON_LAZY_SYMBOL_POINTERS) &&
                        pointerSectionCount < 16) {
                        pointerSections[pointerSectionCount++] = {&sections[s], readOnly};
                    }
                }
            }
        } else if (cmd->cmd == LC_SYMTAB) {
            symtabCmd = reinterpret_cast<const struct symtab_command *>(cmd);
        } else if (cmd->cmd == LC_DYSYMTAB) {
            dysymtabCmd = reinterpret_cast<const struct dysymtab_command *>(cmd);
        }

        cursor += cmd->cmdsize;
    }

    if (pointerSectionCount == 0) {
        return;
    }

    const struct nlist_64 *symtab = nullptr;
    const char *strtab = nullptr;
    const uint32_t *indirectSymtab = nullptr;
    uint32_t nsyms = 0;
    uint32_t strsize = 0;
    uint32_t nindirectsyms = 0;

    if (linkeditSeg != nullptr &&
        symtabCmd != nullptr &&
        dysymtabCmd != nullptr &&
        dysymtabCmd->nindirectsyms > 0) {
        const uintptr_t linkeditBase =
            static_cast<uintptr_t>(slide) + linkeditSeg->vmaddr - linkeditSeg->fileoff;
        symtab = reinterpret_cast<const struct nlist_64 *>(linkeditBase + symtabCmd->symoff);
        strtab = reinterpret_cast<const char *>(linkeditBase + symtabCmd->stroff);
        indirectSymtab = reinterpret_cast<const uint32_t *>(linkeditBase + dysymtabCmd->indirectsymoff);
        nsyms = symtabCmd->nsyms;
        strsize = symtabCmd->strsize;
        nindirectsyms = dysymtabCmd->nindirectsyms;
    }

    for (size_t i = 0; i < pointerSectionCount; ++i) {
        YTKACERebindSymbolSection(pointerSections[i].section,
                                  pointerSections[i].readOnly,
                                  slide,
                                  symtab,
                                  nsyms,
                                  strtab,
                                  strsize,
                                  indirectSymtab,
                                  nindirectsyms);
    }
}

#pragma mark - MTAudioProcessingTap for AVPlayerItem

struct YTKACETapContext {
    AudioStreamBasicDescription asbd;
    bool hasFormat;
};

static void YTKACETapInit(MTAudioProcessingTapRef tap,
                          void *clientInfo,
                          void **tapStorageOut) {
    (void)tap;
    (void)clientInfo;
    YTKACETapContext *ctx = static_cast<YTKACETapContext *>(calloc(1, sizeof(YTKACETapContext)));
    *tapStorageOut = ctx;
}

static void YTKACETapFinalize(MTAudioProcessingTapRef tap) {
    void *storage = MTAudioProcessingTapGetStorage(tap);
    if (storage != nullptr) {
        free(storage);
    }
}

static void YTKACETapPrepare(MTAudioProcessingTapRef tap,
                             CMItemCount maxFrames,
                             const AudioStreamBasicDescription *processingFormat) {
    (void)maxFrames;
    YTKACETapContext *ctx = static_cast<YTKACETapContext *>(MTAudioProcessingTapGetStorage(tap));
    if (ctx != nullptr && processingFormat != nullptr) {
        ctx->asbd = *processingFormat;
        ctx->hasFormat = true;
    }
}

static void YTKACETapUnprepare(MTAudioProcessingTapRef tap) {
    YTKACETapContext *ctx = static_cast<YTKACETapContext *>(MTAudioProcessingTapGetStorage(tap));
    if (ctx != nullptr) {
        ctx->hasFormat = false;
    }
}

static void YTKACETapProcess(MTAudioProcessingTapRef tap,
                             CMItemCount numberFrames,
                             MTAudioProcessingTapFlags flags,
                             AudioBufferList *bufferListInOut,
                             CMItemCount *numberFramesOut,
                             MTAudioProcessingTapFlags *flagsOut) {
    (void)flags;
    OSStatus status = MTAudioProcessingTapGetSourceAudio(tap,
                                                         numberFrames,
                                                         bufferListInOut,
                                                         flagsOut,
                                                         nullptr,
                                                         numberFramesOut);
    if (status != noErr ||
        numberFramesOut == nullptr ||
        *numberFramesOut <= 0 ||
        bufferListInOut == nullptr) {
        return;
    }
    if (!YTKACEMusicHapticsShouldProcessAudio()) {
        return;
    }

    // Avoid duplicate processing if CoreAudio output unit notify is already active.
    const uint64_t nowNs = YTKACEHooksNowNs();
    const uint64_t lastNotifyNs = gLastOutputNotifyNs.load(std::memory_order_relaxed);
    if (nowNs >= lastNotifyNs && (nowNs - lastNotifyNs) < kOutputNotifyFreshWindowNs) {
        return;
    }

    YTKACETapContext *ctx = static_cast<YTKACETapContext *>(MTAudioProcessingTapGetStorage(tap));
    const AudioStreamBasicDescription *fmt = (ctx != nullptr && ctx->hasFormat) ? &ctx->asbd : nullptr;
    YTKACEMusicHapticsProcessAudioBuffer(bufferListInOut,
                                         static_cast<UInt32>(*numberFramesOut),
                                         fmt);
}

static const void *YTKACEAudioTapAttemptedKey = &YTKACEAudioTapAttemptedKey;

static void YTKACEInstallTapOnPlayerItem(AVPlayerItem *item, AVAssetTrack *audioTrack) {
    if (item == nil || audioTrack == nil || item.audioMix != nil) return;

    MTAudioProcessingTapCallbacks callbacks;
    callbacks.version = kMTAudioProcessingTapCallbacksVersion_0;
    callbacks.clientInfo = nullptr;
    callbacks.init = YTKACETapInit;
    callbacks.finalize = YTKACETapFinalize;
    callbacks.prepare = YTKACETapPrepare;
    callbacks.unprepare = YTKACETapUnprepare;
    callbacks.process = YTKACETapProcess;

    MTAudioProcessingTapRef tap = nullptr;
    OSStatus status = MTAudioProcessingTapCreate(kCFAllocatorDefault,
                                                 &callbacks,
                                                 kMTAudioProcessingTapCreationFlag_PostEffects,
                                                 &tap);
    if (status != noErr || tap == nullptr) {
        return;
    }

    AVMutableAudioMix *audioMix = [AVMutableAudioMix audioMix];
    AVMutableAudioMixInputParameters *params =
        [AVMutableAudioMixInputParameters audioMixInputParametersWithTrack:audioTrack];
    params.audioTapProcessor = tap;
    CFRelease(tap);
    audioMix.inputParameters = @[params];
    item.audioMix = audioMix;
}

static void YTKACEAttachAudioTapIfEligible(AVPlayerItem *item) {
    if (item == nil || !YTKACEMusicHapticsShouldProcessAudio()) return;
    if (objc_getAssociatedObject(item, YTKACEAudioTapAttemptedKey) != nil) return;
    if (item.audioMix != nil) return;

    AVAsset *asset = item.asset;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    const BOOL isProtected = asset != nil && asset.hasProtectedContent;
#pragma clang diagnostic pop
    if (asset == nil || isProtected) {
        objc_setAssociatedObject(item, YTKACEAudioTapAttemptedKey, @YES,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        return;
    }

    if ([asset isKindOfClass:AVURLAsset.class]) {
        NSURL *url = ((AVURLAsset *)asset).URL;
        NSString *lowerExt = url.pathExtension.lowercaseString;
        NSString *lowerAbs = url.absoluteString.lowercaseString;
        if ([lowerExt isEqualToString:@"m3u8"] || [lowerAbs containsString:@".m3u8"]) {
            objc_setAssociatedObject(item, YTKACEAudioTapAttemptedKey, @YES,
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            return;
        }
    }

    objc_setAssociatedObject(item, YTKACEAudioTapAttemptedKey, @YES,
                             OBJC_ASSOCIATION_RETAIN_NONATOMIC);

    for (AVPlayerItemTrack *itemTrack in item.tracks) {
        AVAssetTrack *track = itemTrack.assetTrack;
        if (track != nil && [track.mediaType isEqualToString:AVMediaTypeAudio]) {
            YTKACEInstallTapOnPlayerItem(item, track);
            return;
        }
    }

    __weak AVPlayerItem *weakItem = item;
    [asset loadTracksWithMediaType:AVMediaTypeAudio
                 completionHandler:^(NSArray<AVAssetTrack *> *tracks, NSError *error) {
        if (error != nil || tracks.count == 0) return;
        AVAssetTrack *audioTrack = tracks.firstObject;
        dispatch_async(dispatch_get_main_queue(), ^{
            AVPlayerItem *strongItem = weakItem;
            if (strongItem == nil || strongItem.audioMix != nil) return;
            YTKACEInstallTapOnPlayerItem(strongItem, audioTrack);
        });
    }];
}

#pragma mark - Objective-C Hooks (AVSampleBufferAudioRenderer, AVAudioEngine & AVPlayer)

static IMP OriginalSBAREnqueueSampleBuffer;
static IMP OriginalSBARFlush;
static IMP OriginalSBARFlushFromTime;
static IMP OriginalAVAudioEngineStart;
static IMP OriginalAVPlayerPlay;
static IMP OriginalAVPlayerSetRate;
static IMP OriginalAVPlayerReplaceItem;

static void YTKACESBAREnqueueSampleBuffer(id receiver, SEL selector, CMSampleBufferRef sampleBuffer) {
    if (OriginalSBAREnqueueSampleBuffer != NULL) {
        ((void (*)(id, SEL, CMSampleBufferRef))OriginalSBAREnqueueSampleBuffer)(
            receiver, selector, sampleBuffer);
    }
    if (sampleBuffer != nullptr &&
        YTKACEMusicHapticsShouldProcessAudio() &&
        [receiver isKindOfClass:AVSampleBufferAudioRenderer.class]) {
        CMTimebaseRef tb = ((AVSampleBufferAudioRenderer *)receiver).timebase;
        YTKACEMusicHapticsProcessSampleBuffer(sampleBuffer, tb);
    }
}

static void YTKACESBARFlush(id receiver, SEL selector) {
    if (OriginalSBARFlush != NULL) {
        ((void (*)(id, SEL))OriginalSBARFlush)(receiver, selector);
    }
    YTKACEMusicHapticsFlushSampleBufferQueue();
}

static void YTKACESBARFlushFromTime(id receiver, SEL selector, CMTime time, id completionHandler) {
    if (OriginalSBARFlushFromTime != NULL) {
        ((void (*)(id, SEL, CMTime, id))OriginalSBARFlushFromTime)(
            receiver, selector, time, completionHandler);
    }
    YTKACEMusicHapticsFlushSampleBufferQueue();
}

static BOOL YTKACEAVAudioEngineStart(id receiver, SEL selector, NSError * __autoreleasing *outError) {
    BOOL started = OriginalAVAudioEngineStart != NULL
        ? ((BOOL (*)(id, SEL, NSError * __autoreleasing *))OriginalAVAudioEngineStart)(receiver, selector, outError)
        : NO;
    if (started && [receiver isKindOfClass:AVAudioEngine.class]) {
        AVAudioEngine *engine = (AVAudioEngine *)receiver;
        AudioUnit outputUnit = engine.outputNode.audioUnit;
        if (outputUnit != nullptr) {
            YTKACETrackAndAttachOutputUnit(outputUnit);
        }
    }
    return started;
}

static void YTKACEAVPlayerPlay(id receiver, SEL selector) {
    if ([receiver isKindOfClass:AVPlayer.class]) {
        YTKACEAttachAudioTapIfEligible(((AVPlayer *)receiver).currentItem);
    }
    if (OriginalAVPlayerPlay != NULL) {
        ((void (*)(id, SEL))OriginalAVPlayerPlay)(receiver, selector);
    }
}

static void YTKACEAVPlayerSetRate(id receiver, SEL selector, float rate) {
    if (rate > 0.0f && [receiver isKindOfClass:AVPlayer.class]) {
        YTKACEAttachAudioTapIfEligible(((AVPlayer *)receiver).currentItem);
    }
    if (OriginalAVPlayerSetRate != NULL) {
        ((void (*)(id, SEL, float))OriginalAVPlayerSetRate)(receiver, selector, rate);
    }
}

static void YTKACEAVPlayerReplaceItem(id receiver, SEL selector, AVPlayerItem *item) {
    if (OriginalAVPlayerReplaceItem != NULL) {
        ((void (*)(id, SEL, id))OriginalAVPlayerReplaceItem)(receiver, selector, item);
    }
    if (item != nil) {
        YTKACEAttachAudioTapIfEligible(item);
    }
}

} // namespace

@interface YTKACEMusicHapticsButtonCoordinator : NSObject
+ (instancetype)sharedCoordinator;
- (void)registerButton:(UIButton *)button;
- (void)updateButtons;
- (void)presentQuickMenu:(UIButton *)sender;
- (void)handleLongPress:(UILongPressGestureRecognizer *)recognizer;
@end

@implementation YTKACEMusicHapticsButtonCoordinator {
    NSHashTable<UIButton *> *_buttons;
}

+ (instancetype)sharedCoordinator {
    static YTKACEMusicHapticsButtonCoordinator *coordinator;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        coordinator = [YTKACEMusicHapticsButtonCoordinator new];
    });
    return coordinator;
}

- (instancetype)init {
    self = [super init];
    if (self != nil) {
        _buttons = [NSHashTable weakObjectsHashTable];
        [NSNotificationCenter.defaultCenter
            addObserver:self
               selector:@selector(preferencesChanged:)
                   name:YTKACEPreferencesDidChangeNotification
                 object:nil];
    }
    return self;
}

- (void)preferencesChanged:(NSNotification *)notification {
    NSString *key = notification.userInfo[@"key"];
    if (key.length == 0 ||
        [key hasPrefix:@"YTKACE.Preference.MusicHaptics."] ||
        [key isEqualToString:YTKACEMusicHapticsButtonKey] ||
        [key isEqualToString:YTKACEMasterEnabledKey]) {
        [self updateButtons];
    }
}

- (void)registerButton:(UIButton *)button {
    if (button == nil) return;
    [_buttons addObject:button];
    [self updateButtons];
}

- (void)updateButtons {
    const BOOL visible = YTKACEFeatureEnabled(YTKACEMusicHapticsButtonKey);
    const BOOL active = YTKACEFeatureEnabled(YTKACEMusicHapticsEnabledKey);
    NSString *presetLabel = active
        ? YTKACELocalized(YTKACEMusicHapticsPresetName(YTKACECurrentMusicHapticsPreset()))
        : nil;
    for (UIButton *button in _buttons) {
        button.hidden = !visible;
        button.tintColor = active ? UIColor.systemRedColor : UIColor.whiteColor;
        button.accessibilityValue = presetLabel;
    }
}

- (void)handleLongPress:(UILongPressGestureRecognizer *)recognizer {
    if (recognizer.state != UIGestureRecognizerStateBegan) return;
    const BOOL next = !YTKACEFeatureEnabled(YTKACEMusicHapticsEnabledKey);
    YTKACESetPreference(YTKACEMusicHapticsEnabledKey, next);
    [self updateButtons];
    YTKACEShowNotice(next
        ? YTKACELocalized(@"Music Haptics: On")
        : YTKACELocalized(@"Music Haptics: Off"));
}

- (void)presentQuickMenu:(UIButton *)sender {
    const BOOL enabled = YTKACEFeatureEnabled(YTKACEMusicHapticsEnabledKey);
    const YTKACEMusicHapticsPreset currentPreset = YTKACECurrentMusicHapticsPreset();

    NSMutableArray<NSDictionary *> *actions = [NSMutableArray array];
    UIImage *offIcon = [UIImage systemImageNamed:@"waveform.slash"]
        ?: [UIImage systemImageNamed:@"speaker.slash"];
    [actions addObject:@{
        @"title": YTKACELocalized(@"Off"),
        @"icon": offIcon ?: [UIImage new],
        @"check": @(!enabled),
        @"handler": [^{
            YTKACESetPreference(YTKACEMusicHapticsEnabledKey, NO);
            [self updateButtons];
            YTKACEShowNotice(YTKACELocalized(@"Music Haptics: Off"));
        } copy]
    }];

    NSArray<NSNumber *> *presets = @[
        @(YTKACEMusicHapticsPresetFullMusic),
        @(YTKACEMusicHapticsPresetBassOnly),
        @(YTKACEMusicHapticsPresetVocalsMelody),
        @(YTKACEMusicHapticsPresetClubHeavy),
        @(YTKACEMusicHapticsPresetSubtle)
    ];
    NSArray<NSString *> *symbols = @[
        @"music.note.list",
        @"speaker.wave.3.fill",
        @"music.mic",
        @"flame.fill",
        @"sparkles"
    ];

    for (NSUInteger i = 0; i < presets.count; ++i) {
        YTKACEMusicHapticsPreset preset = (YTKACEMusicHapticsPreset)presets[i].integerValue;
        NSString *name = YTKACELocalized(YTKACEMusicHapticsPresetName(preset));
        UIImage *icon = [UIImage systemImageNamed:symbols[i]];
        [actions addObject:@{
            @"title": name,
            @"icon": icon ?: [UIImage new],
            @"check": @(enabled && currentPreset == preset),
            @"handler": [^{
                YTKACEApplyMusicHapticsPreset(preset);
                YTKACESetPreference(YTKACEMusicHapticsEnabledKey, YES);
                [self updateButtons];
                YTKACEShowNotice([NSString stringWithFormat:@"%@: %@",
                    YTKACELocalized(@"Music Haptics"), name]);
            } copy]
        }];
    }

    if (enabled && currentPreset == YTKACEMusicHapticsPresetCustom) {
        UIImage *customIcon = [UIImage systemImageNamed:@"slider.horizontal.3"];
        [actions addObject:@{
            @"title": YTKACELocalized(@"Custom"),
            @"icon": customIcon ?: [UIImage new],
            @"check": @YES,
            @"handler": [^{
                YTKACESetPreference(YTKACEMusicHapticsEnabledKey, YES);
                [self updateButtons];
            } copy]
        }];
    }

    YTKACEPresentNativeSheet(YTKACELocalized(@"Music Haptics"),
                             enabled ? YTKACELocalized(YTKACEMusicHapticsPresetName(currentPreset))
                                     : YTKACELocalized(@"Off"),
                             sender,
                             actions);
}

@end

void YTKACEInstallMusicHapticsHooks(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        Dl_info selfInfo{};
        if (dladdr(reinterpret_cast<const void *>(&YTKACEInstallMusicHapticsHooks), &selfInfo) != 0) {
            gSelfImageHeader = selfInfo.dli_fbase;
        }

        _dyld_register_func_for_add_image(YTKACERebindImageCallback);

        BOOL sbarEnqueue = YTKACEInstallInstanceHook(@"AVSampleBufferAudioRenderer",
                                                     @"enqueueSampleBuffer:",
                                                     (IMP)YTKACESBAREnqueueSampleBuffer,
                                                     &OriginalSBAREnqueueSampleBuffer);
        BOOL sbarFlush = YTKACEInstallInstanceHook(@"AVSampleBufferAudioRenderer",
                                                   @"flush",
                                                   (IMP)YTKACESBARFlush,
                                                   &OriginalSBARFlush);
        BOOL sbarFlushTime = YTKACEInstallInstanceHook(@"AVSampleBufferAudioRenderer",
                                                       @"flushFromSourceTime:completionHandler:",
                                                       (IMP)YTKACESBARFlushFromTime,
                                                       &OriginalSBARFlushFromTime);
        BOOL engineHook = YTKACEInstallInstanceHook(@"AVAudioEngine",
                                                    @"startAndReturnError:",
                                                    (IMP)YTKACEAVAudioEngineStart,
                                                    &OriginalAVAudioEngineStart);
        BOOL playHook = YTKACEInstallInstanceHook(@"AVPlayer",
                                                  @"play",
                                                  (IMP)YTKACEAVPlayerPlay,
                                                  &OriginalAVPlayerPlay);
        BOOL rateHook = YTKACEInstallInstanceHook(@"AVPlayer",
                                                  @"setRate:",
                                                  (IMP)YTKACEAVPlayerSetRate,
                                                  &OriginalAVPlayerSetRate);
        BOOL itemHook = YTKACEInstallInstanceHook(@"AVPlayer",
                                                  @"replaceCurrentItemWithPlayerItem:",
                                                  (IMP)YTKACEAVPlayerReplaceItem,
                                                  &OriginalAVPlayerReplaceItem);

        // Register optional player overlay quick-toggle & preset menu button.
        YTKACERegisterOverlayConfigurator(@"musichaptics", ^(UIView *overlay, UIStackView *stack) {
            (void)overlay;
            YTKACEMusicHapticsButtonCoordinator *coordinator =
                YTKACEMusicHapticsButtonCoordinator.sharedCoordinator;
            UIButton *button = YTKACEOverlayButton(
                stack,
                @"YTKACE Music Haptics",
                @"waveform",
                coordinator,
                @selector(presentQuickMenu:)
            );
            UIImageSymbolConfiguration *configuration =
                [UIImageSymbolConfiguration configurationWithPointSize:20.0
                                                                weight:UIImageSymbolWeightMedium];
            [button setImage:[[UIImage systemImageNamed:@"waveform"
                                      withConfiguration:configuration]
                imageWithRenderingMode:UIImageRenderingModeAlwaysTemplate]
                      forState:UIControlStateNormal];
            static const void *YTKACELongPressKey = &YTKACELongPressKey;
            if (objc_getAssociatedObject(button, YTKACELongPressKey) == nil) {
                UILongPressGestureRecognizer *hold = [[UILongPressGestureRecognizer alloc]
                    initWithTarget:coordinator
                            action:@selector(handleLongPress:)];
                hold.minimumPressDuration = 0.45;
                [button addGestureRecognizer:hold];
                objc_setAssociatedObject(button, YTKACELongPressKey, hold,
                                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            }
            [coordinator registerButton:button];
        });

        // Initialize the CoreHaptics manager once UIKit/main queue is ready.
        dispatch_async(dispatch_get_main_queue(), ^{
            [YTKACEMusicHapticsManager sharedManager];
        });

        YTKACEDownloadLog(@"musichaptics",
                          @"hooks rebound=%u sbar=%d/%d/%d audioEngine=%d avPlayer=%d/%d/%d",
                          gReboundSymbolCount.load(std::memory_order_relaxed),
                          sbarEnqueue, sbarFlush, sbarFlushTime,
                          engineHook, playHook, rateHook, itemHook);
    });
}
