// macOS 14+, ARC. Hardware-scaled ScreenCaptureKit live stream for Skydive.
// Build on macOS:
//   clang++ -std=c++17 -O3 -fobjc-arc -shared -fPIC live/capture.mm \
//     -framework Foundation -framework CoreGraphics -framework CoreMedia \
//     -framework CoreVideo -framework ScreenCaptureKit -o live/capture.dylib
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#import <mach/mach_time.h>
#include <memory>
#include <thread>
#include <vector>

// Callback args: base_ptr, width, height, stride_bytes, age_ms, is_idle
using LiveCallback = void (*)(const uint8_t *, int, int, int, double, int);

static std::atomic<bool> gStop{false};

extern "C" void fv_stream_stop() {
    gStop.store(true, std::memory_order_release);
}

extern "C" int fv_preflight_access() {
    return CGPreflightScreenCaptureAccess() ? 1 : 0;
}

static double mach_ms_per_tick() {
    static const double val = [] {
        mach_timebase_info_data_t t;
        mach_timebase_info(&t);
        return double(t.numer) / double(t.denom) / 1e6;
    }();
    return val;
}

static dispatch_queue_t liveQueue() {
    auto attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                        QOS_CLASS_USER_INTERACTIVE, 0);
    return dispatch_queue_create("skydive.live.frames", attr);
}

@interface SDLiveOutput : NSObject <SCStreamOutput, SCStreamDelegate>
@property(nonatomic) LiveCallback callback;
@property(atomic) BOOL failed;
@end

@implementation SDLiveOutput
- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    self.failed = YES;
}

- (void)stream:(SCStream *)stream
    didOutputSampleBuffer:(CMSampleBufferRef)sample
                   ofType:(SCStreamOutputType)type {
    if (type != SCStreamOutputTypeScreen || !_callback)
        return;
    @autoreleasepool {
        if (!sample || !CMSampleBufferIsValid(sample) || !CMSampleBufferDataIsReady(sample))
            return;
        if (CMGetAttachment(sample, kCMSampleBufferAttachmentKey_DroppedFrameReason, nullptr))
            return;
        NSArray *attachments =
            (__bridge NSArray *)CMSampleBufferGetSampleAttachmentsArray(sample, false);
        NSDictionary *info = attachments.firstObject;
        NSNumber *status = info[SCStreamFrameInfoStatus];
        NSInteger state = [status isKindOfClass:NSNumber.class] ? status.integerValue : -1;
        int idle = (state == SCFrameStatusIdle) ? 1 : 0;
        if (!idle && state != SCFrameStatusComplete && state != SCFrameStatusStarted && state != -1)
            return;
        CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sample);
        if (!pb || CVPixelBufferGetPixelFormatType(pb) != kCVPixelFormatType_32BGRA)
            return;
        int w = int(CVPixelBufferGetWidth(pb));
        int h = int(CVPixelBufferGetHeight(pb));
        int stride = int(CVPixelBufferGetBytesPerRow(pb));
        if (w <= 0 || h <= 0 || stride / 4 < w)
            return;
        if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly))
            return;
        auto base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(pb));
        if (base) {
            id stamp = info[SCStreamFrameInfoDisplayTime];
            uint64_t ticks = [stamp isKindOfClass:NSNumber.class] ? [stamp unsignedLongLongValue] : 0;
            uint64_t now = mach_absolute_time();
            double age_ms = (ticks && now >= ticks) ? double(now - ticks) * mach_ms_per_tick() : NAN;
            _callback(base, w, h, stride, age_ms, idle);
        }
        CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    }
}
@end

static bool pump_until(double seconds, BOOL (^done)(void)) {
    using namespace std::chrono;
    auto end = steady_clock::now() + duration<double>(seconds);
    while (!done()) {
        if (seconds > 0) {
            double left = duration<double>(end - steady_clock::now()).count();
            if (left <= 0)
                return false;
            @autoreleasepool {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, std::min(0.01, left), true);
            }
        } else {
            @autoreleasepool {
                CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.01, true);
            }
        }
    }
    return true;
}

// Hardware-scaled live main display capture at req_w x req_h, up to max_fps.
// seconds <= 0 runs until fv_stream_stop() is called.
// Returns: 0 ok, 1 bad args, 2 permission/display, 3 output, 4 start, 5 stream err, 6 stop
extern "C" int fv_stream_run(double seconds, int req_w, int req_h, int max_fps, int shows_cursor, LiveCallback cb) {
    @autoreleasepool {
        if (!cb || !NSThread.isMainThread || req_w <= 0 || req_h <= 0 || max_fps <= 0)
            return 1;
        gStop.store(false, std::memory_order_release);
        __block BOOL listed = NO;
        __block SCShareableContent *content = nil;
        [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                   onScreenWindowsOnly:YES
                                                     completionHandler:^(SCShareableContent *result,
                                                                         NSError *error) {
                                                       dispatch_async(dispatch_get_main_queue(), ^{
                                                         content = result;
                                                         listed = YES;
                                                       });
                                                     }];
        if (!pump_until(10.0, ^{ return listed; }) || !content)
            return 2;
        SCDisplay *display = nil;
        CGDirectDisplayID mainId = CGMainDisplayID();
        for (SCDisplay *d in content.displays) {
            if (d.displayID == mainId) {
                display = d;
                break;
            }
        }
        if (!display)
            return 2;
        SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:display excludingWindows:@[]];
        SCStreamConfiguration *cfg = [SCStreamConfiguration new];
        cfg.width = req_w;
        cfg.height = req_h;
        cfg.pixelFormat = kCVPixelFormatType_32BGRA;
        cfg.minimumFrameInterval = CMTimeMake(1, max_fps);
        cfg.showsCursor = shows_cursor ? YES : NO;
        cfg.capturesAudio = NO;
        cfg.queueDepth = 3;

        SDLiveOutput *output = [SDLiveOutput new];
        output.callback = cb;
        auto queue = liveQueue();
        SCStream *stream = [[SCStream alloc] initWithFilter:filter configuration:cfg delegate:output];
        if (![stream addStreamOutput:output type:SCStreamOutputTypeScreen sampleHandlerQueue:queue error:nil])
            return 3;

        enum { pending, running, failed, expired };
        auto state = std::make_shared<std::atomic<int>>(pending);
        [stream startCaptureWithCompletionHandler:^(NSError *error) {
          int prev = state->exchange(error ? failed : running);
          if (prev == expired && !error)
              [stream stopCaptureWithCompletionHandler:nil];
        }];
        pump_until(10.0, ^BOOL { return state->load() != pending; });
        bool started = state->exchange(expired) == running;
        if (started) {
            pump_until(seconds, ^BOOL {
              return output.failed || gStop.load(std::memory_order_acquire);
            });
        }
        dispatch_sync(queue, ^{ output.callback = nullptr; });
        [stream removeStreamOutput:output type:SCStreamOutputTypeScreen error:nil];
        if (!started)
            return 4;
        auto stopped = std::make_shared<std::atomic<int>>(0);
        [stream stopCaptureWithCompletionHandler:^(NSError *error) {
          stopped->store(error ? -1 : 1);
        }];
        pump_until(5.0, ^BOOL { return stopped->load() != 0; });
        if (output.failed)
            return 5;
        return stopped->load() == 1 ? 0 : 6;
    }
}

// Synthetic IOSurface generator at exact req_w x req_h for headless end-to-end tests.
// Uses the same CVPixelBuffer + BGRA memory layout and LiveCallback signature.
extern "C" int fv_stream_synth(int frames, int req_w, int req_h, int fps, LiveCallback cb) {
    @autoreleasepool {
        if (!cb || frames <= 0 || req_w <= 64 || req_h <= 64 || fps <= 0)
            return 1;
        gStop.store(false, std::memory_order_release);
        CVPixelBufferRef pb = nullptr;
        NSDictionary *attrs = @{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{}};
        if (CVPixelBufferCreate(nullptr, req_w, req_h, kCVPixelFormatType_32BGRA,
                                (__bridge CFDictionaryRef)attrs, &pb))
            return 2;
        int side = 48;
        int x = 16, y = 16;
        using namespace std::chrono;
        auto period = microseconds(1000000 / fps);
        auto next_t = steady_clock::now();
        for (int i = 0; i < frames && !gStop.load(std::memory_order_acquire); ++i) {
            int oldX = x, oldY = y;
            x = (x + 23) % (req_w - side);
            y = (y + 13) % (req_h - side);
            if (CVPixelBufferLockBaseAddress(pb, 0))
                break;
            auto px = static_cast<uint32_t *>(CVPixelBufferGetBaseAddress(pb));
            int stride = int(CVPixelBufferGetBytesPerRow(pb));
            size_t pitch = size_t(stride) / 4;
            if (i == 0) {
                for (int r = 0; r < req_h; ++r) {
                    uint32_t bg = (r < 28) ? 0xff222a38u : 0xfff2f4f8u;
                    std::fill_n(px + r * pitch, req_w, bg);
                }
            } else {
                for (int r = 0; r < side; ++r)
                    std::fill_n(px + (oldY + r) * pitch + oldX, side, 0xfff2f4f8u);
            }
            uint32_t col = 0xff000000u | ((unsigned(i + 1) * 0x47a31du) & 0x00ffffffu);
            for (int r = 0; r < side; ++r)
                std::fill_n(px + (y + r) * pitch + x, side, col);
            CVPixelBufferUnlockBaseAddress(pb, 0);

            if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) == 0) {
                auto base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(pb));
                cb(base, req_w, req_h, stride, 0.25, 0);
                CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
            }
            next_t += period;
            auto now = steady_clock::now();
            if (next_t > now)
                std::this_thread::sleep_until(next_t);
        }
        CVPixelBufferRelease(pb);
        return 0;
    }
}
