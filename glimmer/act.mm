// macOS 14+, ARC. Native CoreGraphics + NSWorkspace + AXUIElement + SCScreenshotManager
// actuator & safety guards for Skydive RISC-v2 (M2).
//
// Build on macOS (Apple Silicon):
//   clang++ -std=c++17 -O3 -fobjc-arc -shared -fPIC glimmer/act.mm \
//     -framework Foundation -framework AppKit -framework CoreGraphics \
//     -framework ApplicationServices -framework ScreenCaptureKit \
//     -framework ImageIO -framework UniformTypeIdentifiers -o glimmer/act.dylib
#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static constexpr int64_t SKYDIVE_TAG = 0x534B594449564501LL;

static std::atomic<bool> gInterrupted{false};
static std::atomic<int> gInterruptCode{0};  // 1=esc, 2=human_click, 3=human_move, 4=human_scroll
static std::atomic<bool> gWatchdogRunning{false};
static std::atomic<double> gLastAgentX{-9999.0};
static std::atomic<double> gLastAgentY{-9999.0};
static CFMachPortRef gEventTap = nullptr;
static CFRunLoopRef gTapRunLoop = nullptr;

extern "C" int act_has_accessibility() {
    return AXIsProcessTrusted() ? 1 : 0;
}

extern "C" int act_is_interrupted() {
    return gInterrupted.load(std::memory_order_acquire) ? gInterruptCode.load(std::memory_order_acquire) : 0;
}

extern "C" void act_watchdog_clear() {
    gInterrupted.store(false, std::memory_order_release);
    gInterruptCode.store(0, std::memory_order_release);
}

static CGEventRef tapCallback(CGEventTapProxy proxy, CGEventType type, CGEventRef event, void *userInfo) {
    if (type == kCGEventTapDisabledByTimeout || type == kCGEventTapDisabledByUserInput) {
        if (gEventTap)
            CGEventTapEnable(gEventTap, true);
        return event;
    }
    int64_t tag = CGEventGetIntegerValueField(event, kCGEventSourceUserData);
    if (tag == SKYDIVE_TAG)
        return event;

    if (type == kCGEventKeyDown) {
        int64_t code = CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode);
        if (code == 53) {  // Esc key — universal instant kill-switch
            gInterruptCode.store(1, std::memory_order_release);
            gInterrupted.store(true, std::memory_order_release);
        }
    } else if (type == kCGEventLeftMouseDown || type == kCGEventRightMouseDown || type == kCGEventOtherMouseDown) {
        gInterruptCode.store(2, std::memory_order_release);
        gInterrupted.store(true, std::memory_order_release);
    } else if (type == kCGEventScrollWheel) {
        gInterruptCode.store(4, std::memory_order_release);
        gInterrupted.store(true, std::memory_order_release);
    } else if (type == kCGEventMouseMoved) {
        CGPoint p = CGEventGetLocation(event);
        double ax = gLastAgentX.load(std::memory_order_acquire);
        double ay = gLastAgentY.load(std::memory_order_acquire);
        if (ax > -9000.0 && (std::fabs(p.x - ax) > 48.0 || std::fabs(p.y - ay) > 48.0)) {
            gInterruptCode.store(3, std::memory_order_release);
            gInterrupted.store(true, std::memory_order_release);
        }
    }
    return event;
}

extern "C" int act_watchdog_start() {
    if (gWatchdogRunning.exchange(true))
        return 0;
    act_watchdog_clear();
    CGEventMask mask = CGEventMaskBit(kCGEventKeyDown) |
                       CGEventMaskBit(kCGEventLeftMouseDown) |
                       CGEventMaskBit(kCGEventRightMouseDown) |
                       CGEventMaskBit(kCGEventOtherMouseDown) |
                       CGEventMaskBit(kCGEventMouseMoved) |
                       CGEventMaskBit(kCGEventScrollWheel);
    gEventTap = CGEventTapCreate(kCGSessionEventTap, kCGHeadInsertEventTap,
                                 kCGEventTapOptionListenOnly, mask, tapCallback, nullptr);
    if (!gEventTap) {
        gWatchdogRunning.store(false);
        return -1;
    }
    std::thread([] {
        @autoreleasepool {
            gTapRunLoop = CFRunLoopGetCurrent();
            CFRunLoopSourceRef src = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, gEventTap, 0);
            CFRunLoopAddSource(gTapRunLoop, src, kCFRunLoopCommonModes);
            CGEventTapEnable(gEventTap, true);
            CFRunLoopRun();
            CFRunLoopRemoveSource(gTapRunLoop, src, kCFRunLoopCommonModes);
            CFRelease(src);
            gTapRunLoop = nullptr;
        }
    }).detach();
    return 0;
}

extern "C" void act_watchdog_stop() {
    if (!gWatchdogRunning.exchange(false))
        return;
    if (gEventTap) {
        CGEventTapEnable(gEventTap, false);
    }
    if (gTapRunLoop) {
        CFRunLoopStop(gTapRunLoop);
    }
    if (gEventTap) {
        CFRelease(gEventTap);
        gEventTap = nullptr;
    }
    gLastAgentX.store(-9999.0);
    gLastAgentY.store(-9999.0);
}

static void postTagged(CGEventRef ev) {
    if (!ev)
        return;
    CGEventSetIntegerValueField(ev, kCGEventSourceUserData, SKYDIVE_TAG);
    CGEventPost(kCGHIDEventTap, ev);
    CFRelease(ev);
}

extern "C" void act_release_all_modifiers() {
    const uint16_t mods[] = {55, 54, 56, 60, 58, 61, 59, 62};  // cmd/shift/opt/ctrl L+R
    for (uint16_t kc : mods) {
        CGEventRef ev = CGEventCreateKeyboardEvent(nullptr, kc, false);
        if (ev) {
            CGEventSetFlags(ev, 0);
            postTagged(ev);
        }
    }
}

static CGPoint currentCursorPos() {
    CGEventRef ev = CGEventCreate(nullptr);
    if (!ev) return CGPointMake(0, 0);
    CGPoint p = CGEventGetLocation(ev);
    CFRelease(ev);
    return p;
}

extern "C" int act_move(double x, double y) {
    gLastAgentX.store(x, std::memory_order_release);
    gLastAgentY.store(y, std::memory_order_release);
    CGEventRef ev = CGEventCreateMouseEvent(nullptr, kCGEventMouseMoved, CGPointMake(x, y), kCGMouseButtonLeft);
    if (!ev)
        return -1;
    postTagged(ev);
    return 0;
}

// Smooth 120 Hz ease-out cubic cursor glide (feels natural, triggers hover/mouseenter cleanly,
// and checks human-wins interrupt every ~8 ms tick). duration_ms <= 0 chooses adaptive 40..110 ms.
extern "C" int act_glide_to(double x, double y, int duration_ms) {
    CGPoint start = currentCursorPos();
    double dx = x - start.x;
    double dy = y - start.y;
    double dist = std::hypot(dx, dy);
    if (dist < 2.5) {
        return act_move(x, y);
    }
    int dur = duration_ms > 0 ? std::min(duration_ms, 500) : std::max(40, std::min(110, int(35.0 + dist * 0.065)));
    int steps = std::max(4, std::min(30, dur / 8));
    auto step_sleep = std::chrono::microseconds((dur * 1000) / steps);
    for (int i = 1; i <= steps; ++i) {
        if (act_is_interrupted())
            return -2;
        double t = double(i) / double(steps);
        double u = 1.0 - std::pow(1.0 - t, 3.0);  // ease-out cubic: quick start, silky landing
        double cx = start.x + dx * u;
        double cy = start.y + dy * u;
        if (act_move(cx, cy) != 0)
            return -1;
        if (i < steps)
            std::this_thread::sleep_for(step_sleep);
    }
    return 0;
}

// button: 0=left, 1=right, 2=middle; clicks: 1..3; mod_flags: CGEventFlags bitmask
extern "C" int act_click(double x, double y, int button, int clicks, uint64_t mod_flags) {
    if (clicks < 1 || clicks > 3)
        return -1;
    // Smooth ease-out glide to target, then 20 ms hover settle so web/AppKit hitboxes activate cleanly
    int grc = act_glide_to(x, y, 0);
    if (grc != 0)
        return grc;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (act_is_interrupted())
        return -2;

    CGPoint pt = CGPointMake(x, y);
    CGMouseButton mb = button == 1 ? kCGMouseButtonRight : (button == 2 ? kCGMouseButtonCenter : kCGMouseButtonLeft);
    CGEventType downT = button == 1 ? kCGEventRightMouseDown : (button == 2 ? kCGEventOtherMouseDown : kCGEventLeftMouseDown);
    CGEventType upT = button == 1 ? kCGEventRightMouseUp : (button == 2 ? kCGEventOtherMouseUp : kCGEventLeftMouseUp);

    for (int i = 1; i <= clicks; ++i) {
        CGEventRef dn = CGEventCreateMouseEvent(nullptr, downT, pt, mb);
        CGEventRef up = CGEventCreateMouseEvent(nullptr, upT, pt, mb);
        if (!dn || !up) {
            if (dn) CFRelease(dn);
            if (up) CFRelease(up);
            return -1;
        }
        CGEventSetIntegerValueField(dn, kCGMouseEventClickState, i);
        CGEventSetIntegerValueField(up, kCGMouseEventClickState, i);
        if (mod_flags) {
            CGEventSetFlags(dn, static_cast<CGEventFlags>(mod_flags));
            CGEventSetFlags(up, static_cast<CGEventFlags>(mod_flags));
        }
        postTagged(dn);
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
        postTagged(up);
        if (i < clicks)
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    return 0;
}

extern "C" int act_drag(double x1, double y1, double x2, double y2, uint64_t mod_flags, int steps) {
    if (steps < 6) steps = 18;
    if (steps > 60) steps = 60;
    int grc = act_glide_to(x1, y1, 0);
    if (grc != 0) return grc;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CGEventRef dn = CGEventCreateMouseEvent(nullptr, kCGEventLeftMouseDown, CGPointMake(x1, y1), kCGMouseButtonLeft);
    if (!dn) return -1;
    if (mod_flags) CGEventSetFlags(dn, static_cast<CGEventFlags>(mod_flags));
    postTagged(dn);
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    for (int i = 1; i <= steps; ++i) {
        double t = double(i) / double(steps);
        // Ease-in-out cubic for buttery smooth drag (sliders, scrollbars, drag-and-drop)
        double u = (t < 0.5) ? (4.0 * t * t * t) : (1.0 - std::pow(-2.0 * t + 2.0, 3.0) / 2.0);
        double cx = x1 + (x2 - x1) * u;
        double cy = y1 + (y2 - y1) * u;
        if (act_is_interrupted()) {
            CGEventRef abortUp = CGEventCreateMouseEvent(nullptr, kCGEventLeftMouseUp, CGPointMake(cx, cy), kCGMouseButtonLeft);
            postTagged(abortUp);
            return -2;
        }
        gLastAgentX.store(cx, std::memory_order_release);
        gLastAgentY.store(cy, std::memory_order_release);
        CGEventRef dr = CGEventCreateMouseEvent(nullptr, kCGEventLeftMouseDragged, CGPointMake(cx, cy), kCGMouseButtonLeft);
        if (dr) {
            if (mod_flags) CGEventSetFlags(dr, static_cast<CGEventFlags>(mod_flags));
            postTagged(dr);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(14));
    CGEventRef up = CGEventCreateMouseEvent(nullptr, kCGEventLeftMouseUp, CGPointMake(x2, y2), kCGMouseButtonLeft);
    if (up) {
        if (mod_flags) CGEventSetFlags(up, static_cast<CGEventFlags>(mod_flags));
        postTagged(up);
    }
    return 0;
}

extern "C" int act_scroll(double x, double y, int dx, int dy) {
    int grc = act_glide_to(x, y, 45);
    if (grc != 0) return grc;
    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    CGEventRef ev = CGEventCreateScrollWheelEvent(nullptr, kCGScrollEventUnitPixel, 2, dy, dx);
    if (!ev) return -1;
    postTagged(ev);
    return 0;
}

// mode: 0=tap, 1=down, 2=up, 3=hold(hold_ms)
extern "C" int act_key(uint16_t keycode, uint64_t mod_flags, int mode, int hold_ms) {
    if (mode == 0 || mode == 1 || mode == 3) {
        CGEventRef dn = CGEventCreateKeyboardEvent(nullptr, keycode, true);
        if (!dn) return -1;
        if (mod_flags) CGEventSetFlags(dn, static_cast<CGEventFlags>(mod_flags));
        postTagged(dn);
    }
    if (mode == 3 && hold_ms > 0) {
        int left = hold_ms;
        while (left > 0 && !act_is_interrupted()) {
            int step = std::min(left, 25);
            std::this_thread::sleep_for(std::chrono::milliseconds(step));
            left -= step;
        }
    } else if (mode == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (mode == 0 || mode == 2 || mode == 3) {
        CGEventRef up = CGEventCreateKeyboardEvent(nullptr, keycode, false);
        if (!up) return -1;
        if (mod_flags) CGEventSetFlags(up, static_cast<CGEventFlags>(mod_flags));
        postTagged(up);
    }
    return 0;
}

extern "C" int act_type_unicode(const char *utf8) {
    if (!utf8) return -1;
    @autoreleasepool {
        NSString *ns = [NSString stringWithUTF8String:utf8];
        if (!ns) return -1;
        NSUInteger len = [ns length];
        NSUInteger pos = 0;
        UniChar chunk[16];
        while (pos < len) {
            if (act_is_interrupted()) return -2;
            NSUInteger n = std::min<NSUInteger>(16, len - pos);
            [ns getCharacters:chunk range:NSMakeRange(pos, n)];
            CGEventRef dn = CGEventCreateKeyboardEvent(nullptr, 0, true);
            CGEventRef up = CGEventCreateKeyboardEvent(nullptr, 0, false);
            if (!dn || !up) {
                if (dn) CFRelease(dn);
                if (up) CFRelease(up);
                return -1;
            }
            CGEventKeyboardSetUnicodeString(dn, n, chunk);
            CGEventKeyboardSetUnicodeString(up, n, chunk);
            postTagged(dn);
            postTagged(up);
            pos += n;
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        return 0;
    }
}

extern "C" int act_clip_get(char *out_buf, int out_len) {
    if (!out_buf || out_len <= 1) return -1;
    @autoreleasepool {
        NSString *s = [[NSPasteboard generalPasteboard] stringForType:NSPasteboardTypeString];
        if (!s) {
            out_buf[0] = '\0';
            return 0;
        }
        const char *u = [s UTF8String];
        if (!u) {
            out_buf[0] = '\0';
            return 0;
        }
        size_t n = std::min<size_t>(std::strlen(u), size_t(out_len - 1));
        std::memcpy(out_buf, u, n);
        out_buf[n] = '\0';
        return int(n);
    }
}

extern "C" int act_clip_set(const char *utf8) {
    if (!utf8) return -1;
    @autoreleasepool {
        NSString *s = [NSString stringWithUTF8String:utf8];
        if (!s) return -1;
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        [pb clearContents];
        return [pb setString:s forType:NSPasteboardTypeString] ? 0 : -1;
    }
}

// Atomically write BOTH rich HTML and plain UTF-8 onto NSPasteboard, fire Cmd+V,
// wait briefly for the target app (Gmail/Docs/Notion/Notes) to consume it, and restore clipboard.
extern "C" int act_paste_rich(const char *plain_utf8, const char *html_utf8) {
    if (!plain_utf8) return -1;
    @autoreleasepool {
        NSPasteboard *pb = [NSPasteboard generalPasteboard];
        NSString *saved = [[pb stringForType:NSPasteboardTypeString] copy];

        NSString *plain = [NSString stringWithUTF8String:plain_utf8];
        if (!plain) return -1;
        NSString *htmlStr = html_utf8 ? [NSString stringWithUTF8String:html_utf8] : nil;

        [pb clearContents];
        NSMutableArray *types = [NSMutableArray arrayWithObject:NSPasteboardTypeString];
        if (htmlStr && [htmlStr length] > 0)
            [types addObject:NSPasteboardTypeHTML];
        [pb declareTypes:types owner:nil];
        [pb setString:plain forType:NSPasteboardTypeString];
        if (htmlStr && [htmlStr length] > 0)
            [pb setString:htmlStr forType:NSPasteboardTypeHTML];

        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        // Cmd+V (macOS virtual keycode 9 = 'v', kCGEventFlagMaskCommand)
        CGEventRef dn = CGEventCreateKeyboardEvent(nullptr, 9, true);
        CGEventRef up = CGEventCreateKeyboardEvent(nullptr, 9, false);
        if (!dn || !up) {
            if (dn) CFRelease(dn);
            if (up) CFRelease(up);
            return -1;
        }
        CGEventSetFlags(dn, kCGEventFlagMaskCommand);
        CGEventSetFlags(up, kCGEventFlagMaskCommand);
        postTagged(dn);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        postTagged(up);
        std::this_thread::sleep_for(std::chrono::milliseconds(85));

        if (saved) {
            [pb clearContents];
            [pb setString:saved forType:NSPasteboardTypeString];
        }
        return 0;
    }
}

extern "C" int act_open_url(const char *url_utf8) {
    if (!url_utf8) return -1;
    @autoreleasepool {
        NSString *s = [NSString stringWithUTF8String:url_utf8];
        NSURL *u = s ? [NSURL URLWithString:s] : nil;
        if (!u) return -1;
        return [[NSWorkspace sharedWorkspace] openURL:u] ? 0 : -1;
    }
}

static NSString *axStr(AXUIElementRef el, CFStringRef attr) {
    CFTypeRef val = nullptr;
    if (AXUIElementCopyAttributeValue(el, attr, &val) != kAXErrorSuccess || !val)
        return @"";
    NSString *out = @"";
    if (CFGetTypeID(val) == CFStringGetTypeID())
        out = [(__bridge NSString *)val copy];
    CFRelease(val);
    return out;
}

static bool axRect(AXUIElementRef el, CGRect &rect) {
    CFTypeRef posV = nullptr, sizeV = nullptr;
    if (AXUIElementCopyAttributeValue(el, kAXPositionAttribute, &posV) != kAXErrorSuccess || !posV)
        return false;
    if (AXUIElementCopyAttributeValue(el, kAXSizeAttribute, &sizeV) != kAXErrorSuccess || !sizeV) {
        CFRelease(posV);
        return false;
    }
    CGPoint p = CGPointZero;
    CGSize sz = CGSizeZero;
    bool ok = AXValueGetValue((AXValueRef)posV, (AXValueType)kAXValueCGPointType, &p) &&
              AXValueGetValue((AXValueRef)sizeV, (AXValueType)kAXValueCGSizeType, &sz);
    CFRelease(posV);
    CFRelease(sizeV);
    if (ok) rect = CGRectMake(p.x, p.y, sz.width, sz.height);
    return ok;
}

static int writeJsonDict(id obj, char *out_buf, int out_len) {
    NSError *err = nil;
    NSData *d = [NSJSONSerialization dataWithJSONObject:obj options:0 error:&err];
    if (!d || err) return -1;
    size_t n = std::min<size_t>([d length], size_t(out_len - 1));
    std::memcpy(out_buf, [d bytes], n);
    out_buf[n] = '\0';
    return int(n);
}

// Fast (<1 ms) on-click Accessibility probe at logical display coordinates (x, y).
extern "C" int act_ax_at_point(double x, double y, char *out_buf, int out_len) {
    if (!out_buf || out_len <= 2) return -1;
    @autoreleasepool {
        if (!AXIsProcessTrusted()) {
            return writeJsonDict(@{@"trusted": @NO}, out_buf, out_len);
        }
        AXUIElementRef sys = AXUIElementCreateSystemWide();
        AXUIElementRef el = nullptr;
        AXError err = AXUIElementCopyElementAtPosition(sys, float(x), float(y), &el);
        CFRelease(sys);
        if (err != kAXErrorSuccess || !el) {
            return writeJsonDict(@{@"trusted": @YES, @"found": @NO}, out_buf, out_len);
        }
        NSString *role = axStr(el, kAXRoleAttribute);
        NSString *title = axStr(el, kAXTitleAttribute);
        NSString *desc = axStr(el, kAXDescriptionAttribute);
        NSString *val = axStr(el, kAXValueAttribute);
        if ([val length] > 80) val = [val substringToIndex:80];
        CGRect r = CGRectZero;
        bool hasR = axRect(el, r);
        CFRelease(el);
        NSDictionary *res = @{
            @"trusted": @YES,
            @"found": @YES,
            @"role": role ?: @"",
            @"title": title ?: @"",
            @"desc": desc ?: @"",
            @"value": val ?: @"",
            @"rect": hasR ? @[@(r.origin.x), @(r.origin.y), @(r.size.width), @(r.size.height)] : @[]
        };
        return writeJsonDict(res, out_buf, out_len);
    }
}

static bool isCompactInteractiveRole(NSString *role) {
    return [role isEqualToString:@"AXButton"] ||
           [role isEqualToString:@"AXLink"] ||
           [role isEqualToString:@"AXCheckBox"] ||
           [role isEqualToString:@"AXRadioButton"] ||
           [role isEqualToString:@"AXMenuItem"] ||
           [role isEqualToString:@"AXTabButton"] ||
           [role isEqualToString:@"AXPopUpButton"] ||
           [role isEqualToString:@"AXDisclosureTriangle"];
}

// <1 ms Magnetic AX target snapping:
//   - If (x,y) hits a compact interactive control (6..260 x 6..90 pt), returns its exact center.
//   - Otherwise probes an 8-point compass ring at r=12 pt & r=max_radius (<=24 pt) and returns
//     the nearest compact interactive control center (caller still runs destructive-label guard!).
// Returns: 0 = no snap (keep x,y), 1 = snapped inside hit control, 2 = snapped from nearby ring.
extern "C" int act_ax_snap(double x, double y, double max_radius, double *out_x, double *out_y, char *out_buf, int out_len) {
    if (out_x) *out_x = x;
    if (out_y) *out_y = y;
    if (out_buf && out_len > 2) out_buf[0] = '\0';
    @autoreleasepool {
        if (!AXIsProcessTrusted())
            return 0;
        double maxR = std::max(8.0, std::min(max_radius, 32.0));
        AXUIElementRef sys = AXUIElementCreateSystemWide();

        auto probeOne = [&](double px, double py, CGRect &rect, NSString * __autoreleasing *roleOut,
                            NSString * __autoreleasing *titleOut, NSString * __autoreleasing *descOut) -> bool {
            AXUIElementRef el = nullptr;
            if (AXUIElementCopyElementAtPosition(sys, float(px), float(py), &el) != kAXErrorSuccess || !el)
                return false;
            NSString *role = axStr(el, kAXRoleAttribute);
            CGRect r = CGRectZero;
            bool ok = isCompactInteractiveRole(role) && axRect(el, r) &&
                      r.size.width >= 6.0 && r.size.width <= 260.0 &&
                      r.size.height >= 6.0 && r.size.height <= 90.0;
            if (ok) {
                rect = r;
                if (roleOut) *roleOut = role;
                if (titleOut) *titleOut = axStr(el, kAXTitleAttribute);
                if (descOut) *descOut = axStr(el, kAXDescriptionAttribute);
            }
            CFRelease(el);
            return ok;
        };

        CGRect hitR = CGRectZero;
        NSString *role = @"", *title = @"", *desc = @"";
        if (probeOne(x, y, hitR, &role, &title, &desc)) {
            double cx = hitR.origin.x + hitR.size.width * 0.5;
            double cy = hitR.origin.y + hitR.size.height * 0.5;
            CFRelease(sys);
            if (out_x) *out_x = cx;
            if (out_y) *out_y = cy;
            if (out_buf && out_len > 2) {
                writeJsonDict(@{@"snapped": @1, @"role": role ?: @"", @"title": title ?: @"", @"desc": desc ?: @"",
                                @"dx": @(cx - x), @"dy": @(cy - y)}, out_buf, out_len);
            }
            return 1;
        }

        // Probe 8-direction ring at 12 pt and maxR pt to rescue slight VLM misses on small icons
        static const double dirs[8][2] = {
            {1,0},{-1,0},{0,1},{0,-1},{0.707,0.707},{-0.707,0.707},{0.707,-0.707},{-0.707,-0.707}
        };
        double bestDist = 1e9;
        double bestX = x, bestY = y;
        NSString *bestRole = @"", *bestTitle = @"", *bestDesc = @"";
        double radii[2] = {std::min(12.0, maxR), maxR};
        for (int ri = 0; ri < 2; ++ri) {
            double rad = radii[ri];
            for (int di = 0; di < 8; ++di) {
                CGRect r = CGRectZero;
                NSString *cr = @"", *ct = @"", *cd = @"";
                if (probeOne(x + dirs[di][0] * rad, y + dirs[di][1] * rad, r, &cr, &ct, &cd)) {
                    double cx = r.origin.x + r.size.width * 0.5;
                    double cy = r.origin.y + r.size.height * 0.5;
                    double d = std::hypot(cx - x, cy - y);
                    if (d < bestDist && d <= maxR * 1.35) {
                        bestDist = d; bestX = cx; bestY = cy;
                        bestRole = cr; bestTitle = ct; bestDesc = cd;
                    }
                }
            }
            if (bestDist < 1e8) break;  // Prefer closer inner ring
        }
        CFRelease(sys);
        if (bestDist < 1e8) {
            if (out_x) *out_x = bestX;
            if (out_y) *out_y = bestY;
            if (out_buf && out_len > 2) {
                writeJsonDict(@{@"snapped": @2, @"role": bestRole ?: @"", @"title": bestTitle ?: @"", @"desc": bestDesc ?: @"",
                                @"dx": @(bestX - x), @"dy": @(bestY - y)}, out_buf, out_len);
            }
            return 2;
        }
        return 0;
    }
}

// Bounded (<15 ms) on-demand Accessibility micro-probe of frontmost window (max 12 matches).
extern "C" int act_ax_probe(const char *query_utf8, double disp_w, double disp_h, char *out_buf, int out_len) {
    if (!out_buf || out_len <= 2) return -1;
    @autoreleasepool {
        if (!AXIsProcessTrusted()) {
            return writeJsonDict(@{@"trusted": @NO, @"items": @[]}, out_buf, out_len);
        }
        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        if (!front) {
            return writeJsonDict(@{@"trusted": @YES, @"items": @[]}, out_buf, out_len);
        }
        NSString *q = (query_utf8 && query_utf8[0]) ? [[NSString stringWithUTF8String:query_utf8] lowercaseString] : @"";
        AXUIElementRef app = AXUIElementCreateApplication(front.processIdentifier);
        CFTypeRef winVal = nullptr;
        AXError werr = AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, &winVal);
        if (werr != kAXErrorSuccess || !winVal) {
            werr = AXUIElementCopyAttributeValue(app, kAXMainWindowAttribute, &winVal);
        }
        CFRelease(app);
        if (werr != kAXErrorSuccess || !winVal) {
            return writeJsonDict(@{@"trusted": @YES, @"app": front.localizedName ?: @"", @"items": @[]}, out_buf, out_len);
        }

        NSMutableArray *items = [NSMutableArray array];
        struct Node { AXUIElementRef el; int depth; };
        std::vector<Node> queue;
        queue.push_back({(AXUIElementRef)winVal, 0});
        size_t head = 0;
        int visited = 0;
        const int maxVisited = 280;
        const int maxItems = 12;

        while (head < queue.size() && visited < maxVisited && (int)[items count] < maxItems) {
            Node cur = queue[head++];
            visited++;
            NSString *role = axStr(cur.el, kAXRoleAttribute);
            NSString *title = axStr(cur.el, kAXTitleAttribute);
            NSString *desc = axStr(cur.el, kAXDescriptionAttribute);
            NSString *label = ([title length] > 0) ? title : desc;
            bool interactive = [role isEqualToString:@"AXButton"] ||
                               [role isEqualToString:@"AXLink"] ||
                               [role isEqualToString:@"AXTextField"] ||
                               [role isEqualToString:@"AXTextArea"] ||
                               [role isEqualToString:@"AXMenuItem"] ||
                               [role isEqualToString:@"AXRadioButton"] ||
                               [role isEqualToString:@"AXCheckBox"] ||
                               [role isEqualToString:@"AXTabButton"] ||
                               [role isEqualToString:@"AXPopUpButton"];
            if (interactive && [label length] > 0) {
                bool match = ([q length] == 0) ||
                             ([[label lowercaseString] containsString:q]) ||
                             ([[role lowercaseString] containsString:q]);
                CGRect r = CGRectZero;
                if (match && axRect(cur.el, r) && r.size.width > 4 && r.size.height > 4) {
                    int nx = int(std::lround((r.origin.x + r.size.width * 0.5) * 1000.0 / std::max(1.0, disp_w)));
                    int ny = int(std::lround((r.origin.y + r.size.height * 0.5) * 1000.0 / std::max(1.0, disp_h)));
                    if (nx >= 0 && nx <= 1000 && ny >= 0 && ny <= 1000) {
                        NSString *shortLabel = [label length] > 48 ? [label substringToIndex:48] : label;
                        [items addObject:@{@"role": role, @"label": shortLabel, @"x": @(nx), @"y": @(ny)}];
                    }
                }
            }
            if (cur.depth < 6) {
                CFTypeRef kidsVal = nullptr;
                if (AXUIElementCopyAttributeValue(cur.el, kAXChildrenAttribute, &kidsVal) == kAXErrorSuccess && kidsVal) {
                    if (CFGetTypeID(kidsVal) == CFArrayGetTypeID()) {
                        NSArray *kids = (__bridge NSArray *)kidsVal;
                        NSUInteger cap = std::min<NSUInteger>([kids count], 40);
                        for (NSUInteger i = 0; i < cap; ++i) {
                            AXUIElementRef child = (__bridge AXUIElementRef)kids[i];
                            CFRetain(child);
                            queue.push_back({child, cur.depth + 1});
                        }
                    }
                    CFRelease(kidsVal);
                }
            }
            CFRelease(cur.el);
        }
        while (head < queue.size()) {
            CFRelease(queue[head++].el);
        }
        return writeJsonDict(@{@"trusted": @YES, @"app": front.localizedName ?: @"", @"items": items}, out_buf, out_len);
    }
}

// Native Retina foveated zoom crop (z X1 Y1 X2 Y2) using SCScreenshotManager (macOS 14+).
// Writes JPEG directly to out_path; returns 0 on success.
extern "C" int act_capture_retina_crop(double x_pt, double y_pt, double w_pt, double h_pt, const char *out_path) {
    if (!out_path || w_pt < 8 || h_pt < 8) return -1;
    @autoreleasepool {
        __block SCShareableContent *content = nil;
        dispatch_semaphore_t sem1 = dispatch_semaphore_create(0);
        [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                   onScreenWindowsOnly:YES
                                                     completionHandler:^(SCShareableContent *res, NSError *err) {
                                                       content = res;
                                                       dispatch_semaphore_signal(sem1);
                                                     }];
        if (dispatch_semaphore_wait(sem1, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC)) != 0 || !content)
            return -2;
        SCDisplay *display = nil;
        CGDirectDisplayID mainId = CGMainDisplayID();
        for (SCDisplay *d in content.displays) {
            if (d.displayID == mainId) { display = d; break; }
        }
        if (!display) return -2;

        SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:display excludingWindows:@[]];
        SCStreamConfiguration *cfg = [SCStreamConfiguration new];
        double scale = filter.pointPixelScale > 0 ? filter.pointPixelScale : 2.0;
        double pw = std::min(1024.0, std::max(56.0, w_pt * scale));
        double ph = std::min(1024.0, std::max(56.0, h_pt * scale));
        cfg.sourceRect = CGRectMake(x_pt, y_pt, w_pt, h_pt);
        cfg.width = size_t(std::lround(pw));
        cfg.height = size_t(std::lround(ph));
        cfg.showsCursor = NO;

        __block CGImageRef img = nullptr;
        dispatch_semaphore_t sem2 = dispatch_semaphore_create(0);
        [SCScreenshotManager captureImageWithFilter:filter
                                      configuration:cfg
                                  completionHandler:^(CGImageRef sampleImage, NSError *err) {
                                    if (sampleImage && !err) {
                                        CGImageRetain(sampleImage);
                                        img = sampleImage;
                                    }
                                    dispatch_semaphore_signal(sem2);
                                  }];
        if (dispatch_semaphore_wait(sem2, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC)) != 0 || !img)
            return -3;

        NSString *pathStr = [NSString stringWithUTF8String:out_path];
        NSURL *outUrl = [NSURL fileURLWithPath:pathStr];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)outUrl,
                                                                    (__bridge CFStringRef)UTTypeJPEG.identifier,
                                                                    1, nullptr);
        if (!dst) {
            CGImageRelease(img);
            return -4;
        }
        NSDictionary *opts = @{(__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @(0.88)};
        CGImageDestinationAddImage(dst, img, (__bridge CFDictionaryRef)opts);
        bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        return ok ? 0 : -5;
    }
}
