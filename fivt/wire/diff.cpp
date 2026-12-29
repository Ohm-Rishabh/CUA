// Sender: exact comparison against an acknowledged base, optionally with a predicted blit.
// Never trust OS damage lists or action predictions to include every changed pixel.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
namespace {
struct Rect {
    int x, y, w, h;
};
struct Compare {
    const uint32_t *src, *old;
    int w, h, tile;
    Rect dest;
    int dx, dy;
    Rect *out;
    void band(int y) const {
        int bottom = std::min(h, y + tile);
        const int nx = (w + tile - 1) / tile;
        for (int x = 0; x < w; x += tile) {
            const int right = std::min(w, x + tile);
            int l = right, r = x, t = bottom, b = y;
            for (int j = y; j < bottom; ++j) {
                auto compare = [&](int a, int z, int offset) {
                    if (z <= a)
                        return;
                    auto p = src + j * w;
                    auto q = old + (j * w + a + offset);
                    if (!memcmp(p + a, q, 4 * (z - a)))
                        return;
                    int start = a;
                    while (p[a] == q[a - start])
                        ++a;
                    while (p[z - 1] == q[z - 1 - start])
                        --z;
                    l = std::min(l, a);
                    r = std::max(r, z);
                    t = std::min(t, j);
                    b = j + 1;
                };
                if (j < dest.y || j >= dest.y + dest.h || right <= dest.x || x >= dest.x + dest.w)
                    compare(x, right, 0);
                else {
                    int a = std::max(x, dest.x), z = std::min(right, dest.x + dest.w);
                    compare(x, a, 0);
                    compare(a, z, -dy * w - dx);
                    compare(z, right, 0);
                }
            }
            out[(y / tile) * nx + x / tile] = {l, t, std::max(0, r - l), std::max(0, b - t)};
        }
    }
};
} // namespace
extern "C" int fv_diff(const uint32_t *src, const uint32_t *old, int w, int h, int tile,
                       const int *move, Rect *out) {
    int nx = (w + tile - 1) / tile, ny = (h + tile - 1) / tile;
    Compare cmp{src, old, w, h, tile, {move[0], move[1], move[2], move[3]}, move[4], move[5], out};
#ifdef __APPLE__
    if (w * h >= 400000)
        dispatch_apply(ny, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
          cmp.band(i * tile);
        });
    else
#endif
        for (int j = 0; j < ny; j++)
            cmp.band(j * tile);
    // Merge only adjacent rows of dense rectangles. Never merge across screen rows.
    int n = 0;
    for (int i = 0; i < nx * ny; i++) {
        auto a = out[i];
        if (!a.w)
            continue;
        if (n && out[n - 1].x + out[n - 1].w == a.x && out[n - 1].y == a.y && out[n - 1].h == a.h)
            out[n - 1].w += a.w;
        else
            out[n++] = a;
    }
    return n;
}

#include <unordered_map>
// Rank candidate scrolls using distinctive rows. A repeated table line is not
// evidence of which record moved. Hashing is for ranking only, never equality.
extern "C" int fv_scroll(const uint32_t *src, const uint32_t *old, int stride, int x, int y, int w,
                         int h, int limit) {
    auto sig = [&](const uint32_t *line) {
        uint64_t lanes[] = {1, 7, 23, 37};
        int step = std::max(1, w / 384);
        for (int i = 0; i < w; i += step) {
            auto &v = lanes[(i / step) % 4];
            v = (v ^ line[i]) * 1099511628211ULL;
        }
        return ((lanes[0] * 3 + lanes[1]) * 5 + lanes[2]) * 7 + lanes[3];
    };
    std::unordered_map<uint64_t, int> where;
    where.reserve(h * 2);
    for (int j = 0; j < h; j++) {
        auto pair = where.emplace(sig(old + (y + j) * stride + x), j);
        if (!pair.second)
            pair.first->second = -1;
    }
    std::vector<int> votes(2 * limit + 1);
    for (int j = 0; j < h; j++) {
        auto it = where.find(sig(src + (y + j) * stride + x));
        if (it != where.end() && it->second >= 0 && std::abs(j - it->second) <= limit)
            ++votes[limit + j - it->second];
    }
    int peak = limit;
    for (int i = 0; i <= 2 * limit; i++)
        if (votes[i] > votes[peak])
            peak = i;
    return votes[peak] >= std::max(5, h / 200) ? peak - limit : 0;
}
