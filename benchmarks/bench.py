"""Benchmark kvoffset-lab: 9 bảng, mọi số exact (Fraction) hoặc đếm
nguyên trên instance seeded/liệt kê toàn bộ. Chạy:
    python3 -m benchmarks.bench
"""

from fractions import Fraction
import random
import time

from kvoffset.core import (
    F, fp_round, fp_step, quantize_keys, logits, evaluate,
    error_energy_by_axis, correct_axis, correct_direction,
    direction_energy_removed, distortion_bound, gen_instance,
    flip_after_axis_correction,
    census_small, centered_relative_error, protect_evaluation,
    capacity_fraction,
)


def pct(a, b):
    return f"{100 * a / b:.2f}%" if b else "-"


def table1_cliff():
    print("== Bảng 1: offset triệt tiêu exact, méo lượng tử hoá nhảy theo binade ==")
    print("d=32 T=16 q0=8 p=3, 60 instance seeded mỗi m; gap exact bất biến theo m (kiểm chứng từng instance)")
    for m in [F(0), F(1), F(2), F(4), F(6), F(8), F(12), F(16), F(24),
              F(32), F(64), F(128)]:
        rng = random.Random(11)
        flips = 0
        gap = F(0)
        invariant = True
        n = 60
        for _ in range(n):
            keys, q = gen_instance(rng, 32, 16, m, F(8))
            keys0 = [[k[0] - m] + k[1:] for k in keys]
            ex, ex0 = logits(keys, q), logits(keys0, q)
            invariant &= all(ex[i] - ex[0] == ex0[i] - ex0[0]
                             for i in range(16))
            ev = evaluate(keys, q, quantize_keys(keys, 3))
            flips += ev["flip"]
            gap += ev["gap_max"]
        step0 = fp_step(m, 3) if m else F(0)
        print(f"m={str(m):>5} bước trục0={str(step0):>5} flip {flips:>2}/{n} "
              f"méo gap max TB {float(gap / n):.3f} gap-exact-bất-biến={invariant}")


def table2_energy_vs_recovery():
    print("\n== Bảng 2: tỉ phần năng lượng trục offset vs khả năng cứu argmax ==")
    print("m=8 q0=8 p=3 T=16, 80 instance seeded; sửa trục ngẫu nhiên = trung bình mọi trục j>=1")
    for d in [8, 16, 32, 64]:
        rng = random.Random(7)
        flips = fc0 = 0
        frand = F(0)
        share = F(0)
        n = 80
        for _ in range(n):
            keys, q = gen_instance(rng, d, 16, F(8), F(8))
            qk = quantize_keys(keys, 3)
            flips += evaluate(keys, q, qk)["flip"]
            fc0 += evaluate(keys, q, correct_axis(keys, qk, 0))["flip"]
            frand += F(sum(flip_after_axis_correction(keys, q, qk, j)
                           for j in range(1, d)), d - 1)
            e = error_energy_by_axis(keys, qk)
            share += e[0] / sum(e)
        print(f"d={d:>2}: năng lượng trục0 {float(share / n) * 100:5.2f}%  "
              f"flip {flips}/{n} -> sửa trục0 {fc0}/{n}, "
              f"sửa trục ngẫu nhiên TB {float(frand):.1f}/{n}")


def table3_alignment():
    print("\n== Bảng 3: độ thẳng hàng q0 quyết định, năng lượng lỗi không đổi ==")
    print("d=64 m=8 p=3 T=16, 80 instance seeded (cùng seed mọi q0: key giống hệt)")
    for q0 in [F(0), F(1, 2), F(1), F(2), F(4), F(8), F(16)]:
        rng = random.Random(7)
        flips = fc0 = 0
        share = F(0)
        n = 80
        for _ in range(n):
            keys, q = gen_instance(rng, 64, 16, F(8), q0)
            qk = quantize_keys(keys, 3)
            flips += evaluate(keys, q, qk)["flip"]
            fc0 += evaluate(keys, q, correct_axis(keys, qk, 0))["flip"]
            e = error_energy_by_axis(keys, qk)
            share += e[0] / sum(e)
        print(f"q0={str(q0):>5}: năng lượng trục0 {float(share / n) * 100:5.2f}%  "
              f"flip {flips}/{n} -> sửa trục0 {fc0}/{n}")


def table4_grids():
    print("\n== Bảng 4: lưới FP p bit, lưới đều INT, và centered (lưu offset riêng) ==")
    print("d=32 m=32 q0=8 T=16, 60 instance seeded; uniform bước = 2*max|k|/256 (INT8 theo range)")
    rng = random.Random(5)
    insts = [gen_instance(rng, 32, 16, F(32), F(8)) for _ in range(60)]
    for name, fn in [
        ("FP p=2 (E5M2)", lambda k: quantize_keys(k, 2)),
        ("FP p=3 (E4M3)", lambda k: quantize_keys(k, 3)),
        ("FP p=4", lambda k: quantize_keys(k, 4)),
        ("FP p=7", lambda k: quantize_keys(k, 7)),
        ("FP p=10 (FP16)", lambda k: quantize_keys(k, 10)),
        ("uniform INT8 range", lambda k: quantize_keys(
            k, 3, mode="uniform",
            step=2 * max(abs(x) for row in k for x in row) / 256)),
        ("centered p=3", lambda k: quantize_keys(
            k, 3, mode="centered", offset=[F(32)] + [F(0)] * 31)),
        ("centered p=2", lambda k: quantize_keys(
            k, 2, mode="centered", offset=[F(32)] + [F(0)] * 31)),
    ]:
        flips = sum(evaluate(k, q, fn(k))["flip"] for k, q in insts)
        gap = sum(evaluate(k, q, fn(k))["gap_max"] for k, q in insts)
        print(f"{name:>20}: flip {flips}/60  méo gap max TB {float(gap / 60):.4f}")


def table5_position():
    print("\n== Bảng 5: vị trí offset trong binade — trên lưới vs nửa bước ==")
    print("d=32 q0=8 p=3 T=16, 60 instance seeded; m=8 bước trục0=1, u_i0 trong +-1/2")
    for m in [F(8), F(33, 4), F(17, 2), F(35, 4), F(9), F(19, 2), F(10),
              F(12), F(15)]:
        rng = random.Random(11)
        flips = 0
        distinct = F(0)
        n = 60
        for _ in range(n):
            keys, q = gen_instance(rng, 32, 16, m, F(8))
            qk = quantize_keys(keys, 3)
            flips += evaluate(keys, q, qk)["flip"]
            distinct += len({row[0] for row in qk})
        print(f"m={str(m):>6}: số giá trị trục0 phân biệt sau lượng tử hoá TB "
              f"{float(distinct / n):.2f}/16  flip {flips}/{n}")


def table6_layers():
    print("\n== Bảng 6: bảo vệ một lớp — lớp đầu (offset lớn) vs lớp lỗi tương đối centered lớn nhất ==")
    print("L=8 lớp d=32 T=16 p=3; lớp0 m=64 q0=8, lớp còn lại m nhỏ dần, u_range lớn dần; 40 bộ seeded")
    strategies = ["không bảo vệ", "lớp 0", "lỗi tương đối max", "oracle tốt nhất"]
    agg = {s: [0, F(0)] for s in strategies}
    pick_rel = [0] * 8
    trials = 40
    for t in range(trials):
        rng = random.Random(100 + t)
        layers = []
        for layer in range(8):
            if layer == 0:
                keys, q = gen_instance(rng, 32, 16, F(64), F(8),
                                       u_range=2, q_other=F(1, 8))
            else:
                keys, q = gen_instance(rng, 32, 16, F(1, 2 ** layer), F(1),
                                       u_range=4 + 2 * layer,
                                       q_other=F(1, 2))
            layers.append((keys, q))
        rel = [centered_relative_error(k, 3) for k, _ in layers]
        best_rel = max(range(8), key=lambda i: rel[i])
        pick_rel[best_rel] += 1
        oracle = min(range(8),
                     key=lambda i: protect_evaluation(layers, 3, i)[1])
        for name, prot in [("không bảo vệ", None), ("lớp 0", 0),
                           ("lỗi tương đối max", best_rel),
                           ("oracle tốt nhất", oracle)]:
            fl, gap = protect_evaluation(layers, 3, prot)
            agg[name][0] += fl
            agg[name][1] += gap
    print(f"tiêu chí lỗi tương đối chọn lớp: {pick_rel} (40 bộ)")
    for s in strategies:
        fl, gap = agg[s]
        print(f"{s:>20}: tổng flip {fl}/{trials * 8} lớp-instance, "
              f"tổng méo gap max TB/bộ {float(gap / trials):.3f}")


def table7_capacity():
    print("\n== Bảng 7: dung lượng khi bảo vệ key một lớp (FP16 thay FP8, value vẫn FP8) ==")
    for layers in [4, 8, 16, 28, 32, 56, 80]:
        cap = capacity_fraction(layers)
        print(f"L={layers:>2}: giữ {cap} = {float(cap) * 100:.4f}% dung lượng FP8")
    print("Đối chiếu số học với abstract (chưa tái lập hệ thống): 98,25% khớp "
          f"L=28 bảo vệ key-only: 56/57 = {float(F(56, 57)) * 100:.4f}%; "
          "512 byte/token thêm = chiều key-value 512 x (2-1) byte.")


def table8_margin_bound():
    print("\n== Bảng 8: flip chỉ khi méo vượt margin; cận méo exact ==")
    print("d=32 m=16 q0=8 p=3 T=16, 200 instance seeded")
    rng = random.Random(3)
    buckets = [(F(0), F(1, 2)), (F(1, 2), F(1)), (F(1), F(2)),
               (F(2), F(4)), (F(4), None)]
    counts = [[0, 0] for _ in buckets]
    bound_ok = 0
    n = 200
    for _ in range(n):
        keys, q = gen_instance(rng, 32, 16, F(16), F(8))
        qk = quantize_keys(keys, 3)
        ev = evaluate(keys, q, qk)
        steps = [fp_step(max(abs(keys[i][j]) for i in range(16)), 3)
                 if any(keys[i][j] for i in range(16)) else F(0)
                 for j in range(32)]
        bound_ok += ev["gap_max"] <= distortion_bound(q, steps)
        for bi, (lo, hi) in enumerate(buckets):
            if ev["margin"] >= lo and (hi is None or ev["margin"] < hi):
                counts[bi][0] += 1
                counts[bi][1] += ev["flip"]
    for (lo, hi), (tot, fl) in zip(buckets, counts):
        print(f"margin [{lo}, {hi if hi is not None else 'inf'}): "
              f"flip {fl}/{tot} = {pct(fl, tot)}")
    print(f"cận méo gap sum_j |q_j| step_j đúng {bound_ok}/{n} instance")


def table9_census():
    print("\n== Bảng 9: census liệt kê toàn bộ d=2 T=3, u trên lưới 5x5 ==")
    grid = [F(k, 4) for k in range(-2, 3)]
    q = [F(4), F(1, 2)]
    for m in [F(0), F(1), F(2), F(4), F(8), F(16)]:
        total, flips, fc0, fc1 = census_small(m, 3, q, grid)
        print(f"m={str(m):>3}: flip {flips}/{total} = {pct(flips, total)}; "
              f"sửa trục0 còn {fc0} ({pct(fc0, total)}), "
              f"sửa trục1 còn {fc1} ({pct(fc1, total)})")
    # hướng chéo cùng năng lượng: xoá lỗi dọc (1,1)/sqrt2 so trục 0
    print("Hướng sửa trên instance d=32 m=8 q0=8 (60 seeded): năng lượng xoá TB và flip còn lại")
    rng = random.Random(9)
    insts = [gen_instance(rng, 32, 16, F(8), F(8)) for _ in range(60)]
    base = sum(evaluate(k, q, quantize_keys(k, 3))["flip"] for k, q in insts)
    print(f"không sửa: flip {base}/60")
    for name, direction in [("trục 0 (offset)", [F(1)] + [F(0)] * 31),
                            ("chéo trục0+1", [F(1), F(1)] + [F(0)] * 30),
                            ("trục 1", [F(0), F(1)] + [F(0)] * 30)]:
        flips = 0
        removed = F(0)
        total_e = F(0)
        for keys, q in insts:
            qk = quantize_keys(keys, 3)
            flips += evaluate(keys, q,
                              correct_direction(keys, qk, direction))["flip"]
            removed += direction_energy_removed(keys, qk, direction)
            total_e += sum(error_energy_by_axis(keys, qk))
        print(f"{name:>16}: xoá {float(removed / total_e) * 100:5.2f}% năng lượng, "
              f"flip còn {flips}/60")


if __name__ == "__main__":
    t0 = time.time()
    table1_cliff()
    table2_energy_vs_recovery()
    table3_alignment()
    table4_grids()
    table5_position()
    table6_layers()
    table7_capacity()
    table8_margin_bound()
    table9_census()
    print(f"\nTổng thời gian benchmark: {time.time() - t0:.1f} giây")
