"""Training state layout and native source overlay."""
def once(s, key, value):
    if s.count(key) != 1:
        raise ValueError((key, s.count(key)))
    return s.replace(key, value)


def span(s, start, end, value=""):
    i = s.index(start)
    j = s.index(end, i + len(start))
    return once(s, s[i:j], value)


def render(src, *, tagged=False):
    if tagged:
        init = "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"
        src = once(src, init, init + '\n    m.attr("packed_training") = true;')
    src = span(src, "    if constexpr (DUMP_ROUTE) {\n        if (val0)", "    // Publish both sets")
    mark = "    int r0 = __popc(bm0"
    src = once(src, mark, """    if constexpr (DUMP_ROUTE) {
        if (lane == 0) {
            const int stride = (NB64 + 31) >> 5;
            auto words = reinterpret_cast<uint32_t*>(ROUTE_OUT) + (size_t)t * stride;
            if (g*8 + lw < stride) words[g*8 + lw] = bm0;
            if (g*8 + 4 + lw < stride) words[g*8 + 4 + lw] = bm1;
        }
    }
""" + mark)
    mark = "    // @trace core.end\n    n_ex_buf += n_ex_g;\n}"
    src = once(src, mark, mark + """
if constexpr (DUMP_ROUTE) {
    const int qrow = 128 * qm + row;
    if (st == 0 && qrow < T_q) {
        auto b = reinterpret_cast<float*>(ROUTE_OUT) + (size_t)H * NQ * ((NB64 + 31) >> 5);
        b[(size_t)h * T_q + qrow] = basis;
    }
}""")
    mark = "float inv_l = (lv > 1e-20f)"
    src = once(src, mark, """if constexpr (DUMP_ROUTE) {
    if (q_pos < T_q) {
        auto b = reinterpret_cast<float*>(ROUTE_OUT) + (size_t)H * NQ * ((NB64 + 31) >> 5);
        b[(size_t)(H + h) * T_q + q_pos] = lv;
    }
}
""" + mark)
    return once(src, 'Route_out.numel() >= (int64_t)H * NQ * NB64, "route_out too small"',
                """Route_out.is_contiguous() && Route_out.device() == Q4_pack.device() &&
        ((uintptr_t)rp & 3) == 0 &&
        Route_out.numel() == 4LL * H * (NQ * ((NB64 + 31LL) >> 5) + 2 * T_q),
        "need aligned training state [uint32 mask, FP32 basis, FP32 denominator]" """)


def allocate(b):
    import torch
    h, nq, nk, t = b["H"], b["NQ"], b["NB64"], b["T_q"]
    n = h * nq * ((nk+31)//32)
    raw = torch.empty(4*(n+2*h*t), device=b["o"].device, dtype=torch.uint8)
    words = raw[:4*n].view(torch.uint32).reshape(h, nq, -1)
    basis, denom = raw[4*n:].view(torch.float32).reshape(2, h, t).unbind(0)
    return dict(b, ro=raw), (words, basis, denom)
