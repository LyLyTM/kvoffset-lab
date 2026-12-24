"""Mô hình đồ chơi chính xác tuyệt đối của lỗi lượng tử hoá KV cache
nằm ở hướng offset chung của key.

Lấy cảm hứng từ abstract arXiv:2612.38796 (Song và cộng sự, nộp
23/12/2026): offset chung triệt tiêu trong attention exact nhưng đổi
cách FP8 làm tròn từng key; gỡ lỗi dọc hướng offset chỉ xoá 5,44%
năng lượng lỗi mà accuracy nhảy 6% -> 89%, còn sửa ngẫu nhiên cùng
năng lượng chỉ đạt 5,3% (khẳng định của tác giả, chưa tái lập ở đây).

Mô hình tự định nghĩa, mọi số là fractions.Fraction:

- Mỗi key là k_i = m*e_0 + u_i: một offset chung m trên trục 0 cộng
  phần centered u_i nhỏ. Query q có thành phần q_0 (độ thẳng hàng
  với hướng offset) và các thành phần còn lại.
- Logit exact s_i = q.k_i. Hạng tử q_0*m chung cho mọi token nên
  triệt tiêu trong hiệu logit (gap) và argmax: attention exact
  không thấy offset.
- Lượng tử hoá floating-point p bit mantissa: trong binade
  [2^e, 2^(e+1)) bước lưới là 2^(e-p), làm tròn nửa xa 0. Offset lớn
  đẩy toạ độ trục 0 vào binade cao -> bước thô -> sai số làm tròn
  trục 0 khác nhau từng token, không còn triệt tiêu trong gap.
- Thước đo exact: argmax có lật không, méo gap tối đa/trung bình,
  số cặp đảo thứ hạng, năng lượng lỗi theo trục. Không dùng softmax
  (siêu việt); argmax/gap là phần quyết định mà softmax khuếch đại.
"""

from fractions import Fraction
from functools import lru_cache
import itertools
import random

F = Fraction


# ---------------------------------------------------------------- lưới FP

def fp_binade(x):
    """e sao cho 2^e <= |x| < 2^(e+1). x != 0."""
    ax = abs(x)
    e = ax.numerator.bit_length() - ax.denominator.bit_length()

    def cmp_pow(k):
        # so |x| với 2^k
        if k >= 0:
            rhs = ax.denominator << k
            return (ax.numerator > rhs) - (ax.numerator < rhs)
        lhs = ax.numerator << (-k)
        return (lhs > ax.denominator) - (lhs < ax.denominator)

    while cmp_pow(e) < 0:
        e -= 1
    while cmp_pow(e + 1) >= 0:
        e += 1
    return e


def fp_step(x, p):
    """Bước lưới FP p bit mantissa tại độ lớn |x| (x != 0)."""
    k = fp_binade(x) - p
    return F(1 << k) if k >= 0 else F(1, 1 << (-k))


def _round_to_step(x, step):
    """Làm tròn x về bội của step, nửa xa 0. Exact."""
    if x == 0:
        return F(0)
    n = abs(x) / step
    fl = n.numerator // n.denominator
    if n - fl >= F(1, 2):
        fl += 1
    r = fl * step
    return r if x > 0 else -r


@lru_cache(maxsize=None)
def fp_round(x, p):
    """Lượng tử hoá floating-point p bit mantissa (FP8 E4M3: p=3,
    E5M2: p=2; FP16: p=10). Không mô hình subnormal/tràn: lưới kéo
    dài vô hạn hai phía, chỉ giữ cơ chế bước nhân đôi theo binade."""
    if x == 0:
        return F(0)
    return _round_to_step(x, fp_step(x, p))


def uniform_round(x, step):
    """Lượng tử hoá lưới đều (kiểu INT) bước cố định."""
    return _round_to_step(x, step)


def quantize_keys(keys, p, mode="fp", offset=None, step=None):
    """Lượng tử hoá từng toạ độ.

    mode="fp": lưới FP p bit.
    mode="uniform": lưới đều bước `step` mọi trục.
    mode="centered": trừ offset chung (vector) trước, lượng tử hoá
        phần centered bằng lưới FP, cộng offset exact trở lại —
        tức offset được lưu riêng một lần, không qua lưới thô.
    """
    out = []
    for k in keys:
        if mode == "fp":
            out.append([fp_round(x, p) for x in k])
        elif mode == "uniform":
            out.append([uniform_round(x, step) for x in k])
        elif mode == "centered":
            out.append([offset[j] + fp_round(k[j] - offset[j], p)
                        for j in range(len(k))])
        else:
            raise ValueError(mode)
    return out


# ---------------------------------------------------------------- attention exact

def logits(keys, q):
    return [sum(q[j] * k[j] for j in range(len(q))) for k in keys]


def argmax_tiebreak(scores):
    """Argmax, hoà thì chỉ số nhỏ nhất thắng (quy ước tường minh)."""
    return max(range(len(scores)), key=lambda i: (scores[i], -i))


def margin(scores):
    """Hiệu logit lớn nhất trừ lớn nhì (0 nếu hoà ở đỉnh)."""
    s = sorted(scores, reverse=True)
    return s[0] - s[1] if len(s) > 1 else F(0)


def gap_distortion(exact, approx):
    """Méo của hiệu logit từng cặp so với token 0: (max, mean) exact.
    Gap là đại lượng attention thật sự dùng; hằng số chung triệt tiêu."""
    ds = [abs((approx[i] - approx[0]) - (exact[i] - exact[0]))
          for i in range(len(exact))]
    return max(ds), sum(ds) / len(ds)


def inversions(exact, approx):
    """Số cặp (i<j) mà thứ tự logit bị đảo nghiêm ngặt."""
    n = 0
    for i, j in itertools.combinations(range(len(exact)), 2):
        de = exact[i] - exact[j]
        da = approx[i] - approx[j]
        if de * da < 0:
            n += 1
    return n


def evaluate(keys, q, approx_keys):
    """So attention trên key xấp xỉ với exact. Trả dict exact."""
    ex = logits(keys, q)
    ap = logits(approx_keys, q)
    gmax, gmean = gap_distortion(ex, ap)
    return {
        "flip": argmax_tiebreak(ex) != argmax_tiebreak(ap),
        "gap_max": gmax,
        "gap_mean": gmean,
        "inversions": inversions(ex, ap),
        "margin": margin(ex),
    }


# ---------------------------------------------------------------- năng lượng lỗi & sửa lỗi

def error_energy_by_axis(keys, approx_keys):
    """Tổng bình phương sai số lượng tử hoá theo từng trục."""
    d = len(keys[0])
    return [sum((approx_keys[i][j] - keys[i][j]) ** 2
                for i in range(len(keys))) for j in range(d)]


def correct_axis(keys, approx_keys, axis):
    """Sửa hoàn hảo một trục: đặt lại toạ độ exact trên trục đó,
    giữ nguyên lỗi mọi trục khác. Năng lượng xoá = năng lượng trục."""
    out = [row[:] for row in approx_keys]
    for i in range(len(keys)):
        out[i][axis] = keys[i][axis]
    return out


def correct_direction(keys, approx_keys, direction):
    """Xoá thành phần lỗi dọc hướng `direction` (chiếu trực giao):
    k'_i = k^_i - ((k^_i - k_i).d / d.d) d. Năng lượng xoá exact là
    tổng ((e_i.d)^2 / d.d)."""
    dd = sum(x * x for x in direction)
    out = []
    for i in range(len(keys)):
        e = [approx_keys[i][j] - keys[i][j] for j in range(len(direction))]
        alpha = sum(e[j] * direction[j] for j in range(len(direction))) / dd
        out.append([approx_keys[i][j] - alpha * direction[j]
                    for j in range(len(direction))])
    return out


def direction_energy_removed(keys, approx_keys, direction):
    dd = sum(x * x for x in direction)
    total = F(0)
    for i in range(len(keys)):
        e = [approx_keys[i][j] - keys[i][j] for j in range(len(direction))]
        total += sum(e[j] * direction[j] for j in range(len(direction))) ** 2 / dd
    return total


def distortion_bound(q, steps):
    """Cận trên méo gap: mỗi logit lệch tối đa sum_j |q_j| step_j / 2,
    gap lệch tối đa gấp đôi. steps[j] là bước lưới trục j."""
    return sum(abs(q[j]) * steps[j] for j in range(len(q)))


# ---------------------------------------------------------------- sinh instance

def gen_instance(rng, d, tokens, m, q0, u0_half=F(1, 2), u_range=8,
                 q_other=F(1, 4)):
    """Một instance seeded: key = m*e_0 + u_i, u_i0 trong
    [-u0_half, u0_half] lưới 1/64, các toạ độ khác đều trong
    [-u_range, u_range] lưới 1/64; q_0 cho trước, q_j (j>=1) đều
    trong [-q_other, q_other] lưới 1/16. Mọi giá trị Fraction."""
    keys = []
    lim0 = int(u0_half * 64)
    for _ in range(tokens):
        row = [m + F(rng.randint(-lim0, lim0), 64)]
        row += [F(rng.randint(-u_range * 64, u_range * 64), 64)
                for _ in range(d - 1)]
        keys.append(row)
    qo = int(q_other * 16)
    q = [q0] + [F(rng.randint(-qo, qo), 16) for _ in range(d - 1)]
    return keys, q


def census_small(m, p, q, grid):
    """Census liệt kê toàn bộ: d=2, T=3 token, u_i thuộc grid x grid.
    Trả (tổng, số flip, số flip sau sửa trục 0, số flip sau sửa trục 1).
    Liệt kê exact, không lấy mẫu."""
    cells = [(a, b) for a in grid for b in grid]
    total = flips = flips_c0 = flips_c1 = 0
    for us in itertools.product(cells, repeat=3):
        keys = [[m + u[0], u[1]] for u in us]
        qk = quantize_keys(keys, p)
        total += 1
        flips += evaluate(keys, q, qk)["flip"]
        flips_c0 += evaluate(keys, q, correct_axis(keys, qk, 0))["flip"]
        flips_c1 += evaluate(keys, q, correct_axis(keys, qk, 1))["flip"]
    return total, flips, flips_c0, flips_c1


# ---------------------------------------------------------------- nhiều lớp & bảo vệ lớp

def centered_relative_error(keys, p):
    """Lỗi tương đối centered của một lớp: năng lượng lỗi khi lượng
    tử hoá phần centered (trừ trung bình từng trục) chia năng lượng
    phần centered. Đây là tiêu chí 'lớp lỗi tương đối lớn nhất'."""
    d = len(keys[0])
    t = len(keys)
    mean = [sum(keys[i][j] for i in range(t)) / t for j in range(d)]
    centered = [[keys[i][j] - mean[j] for j in range(d)] for i in range(t)]
    approx = quantize_keys(centered, p)
    num = sum((approx[i][j] - centered[i][j]) ** 2
              for i in range(t) for j in range(d))
    den = sum(centered[i][j] ** 2 for i in range(t) for j in range(d))
    return num / den if den else F(0)


def protect_evaluation(layers, p, protect):
    """layers: list (keys, q). protect: chỉ số lớp được giữ exact,
    hoặc None. Trả (tổng số lớp flip, tổng méo gap max)."""
    flips = 0
    total_gap = F(0)
    for idx, (keys, q) in enumerate(layers):
        approx = keys if idx == protect else quantize_keys(keys, p)
        ev = evaluate(keys, q, approx)
        flips += ev["flip"]
        total_gap += ev["gap_max"]
    return flips, total_gap


def capacity_fraction(layers, protect_keys_only=True, low_bytes=1,
                      high_bytes=2):
    """Tỉ lệ dung lượng cache còn giữ được so với toàn bộ low_bytes,
    khi bảo vệ key của 1 lớp ở high_bytes (value vẫn low_bytes).
    Cache gồm key+value mọi lớp; bảo vệ chỉ key lớp đầu thêm
    (high-low) byte cho 1 trong 2*layers khối."""
    blocks = 2 * layers
    base = blocks * low_bytes
    extra = (high_bytes - low_bytes) if protect_keys_only \
        else 2 * (high_bytes - low_bytes)
    return F(base, base + extra)


def flip_after_axis_correction(keys, q, approx_keys, axis):
    """Flip sau khi sửa một trục, tính qua delta logit exact:
    logit sau sửa = logit xấp xỉ - q_axis * lỗi trục. Tương đương
    evaluate(keys, q, correct_axis(...)) nhưng O(T) thay O(T*d)."""
    ex = logits(keys, q)
    ap = logits(approx_keys, q)
    fixed = [ap[i] - q[axis] * (approx_keys[i][axis] - keys[i][axis])
             for i in range(len(keys))]
    return argmax_tiebreak(ex) != argmax_tiebreak(fixed)
