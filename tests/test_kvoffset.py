"""Test kvoffset-lab: mọi kỳ vọng là số exact tính tay hoặc bất biến
cấu trúc, không chép số benchmark seeded trừ census liệt kê nhỏ."""

import random
import unittest
from fractions import Fraction

from kvoffset.core import (
    F, fp_binade, fp_step, fp_round, uniform_round, quantize_keys,
    logits, argmax_tiebreak, margin, gap_distortion, inversions,
    evaluate, error_energy_by_axis, correct_axis, correct_direction,
    direction_energy_removed, distortion_bound, gen_instance,
    census_small, centered_relative_error, protect_evaluation,
    capacity_fraction, flip_after_axis_correction,
)


class TestFpGrid(unittest.TestCase):
    def test_binade(self):
        self.assertEqual(fp_binade(F(1)), 0)
        self.assertEqual(fp_binade(F(3, 2)), 0)
        self.assertEqual(fp_binade(F(2)), 1)
        self.assertEqual(fp_binade(F(1, 3)), -2)
        self.assertEqual(fp_binade(F(-100)), 6)

    def test_step_doubles_per_binade(self):
        self.assertEqual(fp_step(F(8), 3), F(1))
        self.assertEqual(fp_step(F(15), 3), F(1))
        self.assertEqual(fp_step(F(16), 3), F(2))
        self.assertEqual(fp_step(F(1, 2), 3), F(1, 16))

    def test_round_values(self):
        self.assertEqual(fp_round(F(0), 3), F(0))
        self.assertEqual(fp_round(F(100), 3), F(104))   # bước 16 ở binade 6
        self.assertEqual(fp_round(F(101), 2), F(96))    # bước 32
        self.assertEqual(fp_round(F(1, 3), 3), F(11, 32))
        self.assertEqual(fp_round(F(-100), 3), F(-104))

    def test_round_half_away_from_zero(self):
        self.assertEqual(fp_round(F(17, 2), 3), F(9))   # 8,5 bước 1
        self.assertEqual(fp_round(F(-17, 2), 3), F(-9))

    def test_round_idempotent_and_error_bound(self):
        rng = random.Random(1)
        for _ in range(200):
            x = F(rng.randint(-10000, 10000), 64)
            for p in (2, 3, 7):
                r = fp_round(x, p)
                self.assertEqual(fp_round(r, p), r)
                if x:
                    self.assertLessEqual(abs(r - x), fp_step(x, p) / 2)

    def test_uniform_round(self):
        self.assertEqual(uniform_round(F(7, 4), F(1, 2)), F(2))
        self.assertEqual(uniform_round(F(-7, 4), F(1, 2)), F(-2))
        self.assertEqual(uniform_round(F(1, 8), F(1, 2)), F(0))


class TestCancellation(unittest.TestCase):
    def test_offset_cancels_exactly(self):
        rng = random.Random(2)
        keys, q = gen_instance(rng, 16, 8, F(64), F(8))
        keys0 = [[k[0] - 64] + k[1:] for k in keys]
        ex, ex0 = logits(keys, q), logits(keys0, q)
        for i in range(8):
            self.assertEqual(ex[i] - ex[0], ex0[i] - ex0[0])
        self.assertEqual(argmax_tiebreak(ex), argmax_tiebreak(ex0))
        self.assertEqual(margin(ex), margin(ex0))

    def test_quantization_breaks_cancellation(self):
        # u_i0 = +-1/4, m=8 bước 1: cả hai làm tròn về 8, thông tin trục 0 mất
        keys = [[F(33, 4), F(0)], [F(31, 4), F(0)]]
        q = [F(4), F(1)]
        qk = quantize_keys(keys, 3)
        self.assertEqual([row[0] for row in qk], [F(8), F(8)])
        ev = evaluate(keys, q, qk)
        self.assertEqual(ev["gap_max"], F(2))  # gap exact 2, gap lượng tử 0

    def test_centered_recovers_fine_grid(self):
        keys = [[F(33, 4), F(0)], [F(31, 4), F(0)]]
        qk = quantize_keys(keys, 3, mode="centered", offset=[F(8), F(0)])
        self.assertEqual(qk, keys)  # +-1/4 nằm đúng lưới mịn


class TestMetrics(unittest.TestCase):
    def test_argmax_tiebreak_and_margin(self):
        self.assertEqual(argmax_tiebreak([F(1), F(3), F(3)]), 1)
        self.assertEqual(margin([F(1), F(3), F(3)]), F(0))
        self.assertEqual(margin([F(1), F(5), F(3)]), F(2))

    def test_gap_distortion_and_inversions(self):
        ex = [F(0), F(2), F(5)]
        ap = [F(10), F(13), F(12)]  # hằng số chung +10 triệt tiêu một phần
        gmax, gmean = gap_distortion(ex, ap)
        self.assertEqual(gmax, F(3))
        self.assertEqual(gmean, F(4, 3))
        self.assertEqual(inversions(ex, ap), 1)

    def test_distortion_bound_holds(self):
        rng = random.Random(3)
        for _ in range(30):
            keys, q = gen_instance(rng, 16, 12, F(16), F(8))
            qk = quantize_keys(keys, 3)
            ev = evaluate(keys, q, qk)
            steps = []
            for j in range(16):
                mx = max(abs(keys[i][j]) for i in range(12))
                steps.append(fp_step(mx, 3) if mx else F(0))
            self.assertLessEqual(ev["gap_max"], distortion_bound(q, steps))


class TestCorrection(unittest.TestCase):
    def test_correct_axis_energy(self):
        rng = random.Random(4)
        keys, q = gen_instance(rng, 16, 8, F(8), F(8))
        qk = quantize_keys(keys, 3)
        e = error_energy_by_axis(keys, qk)
        fixed = correct_axis(keys, qk, 0)
        e2 = error_energy_by_axis(keys, fixed)
        self.assertEqual(e2[0], F(0))
        self.assertEqual(e2[1:], e[1:])
        self.assertEqual(sum(e) - sum(e2), e[0])

    def test_correct_direction_axis_equals_axis(self):
        rng = random.Random(4)
        keys, q = gen_instance(rng, 8, 6, F(8), F(8))
        qk = quantize_keys(keys, 3)
        d = [F(1)] + [F(0)] * 7
        self.assertEqual(correct_direction(keys, qk, d),
                         correct_axis(keys, qk, 0))
        self.assertEqual(direction_energy_removed(keys, qk, d),
                         error_energy_by_axis(keys, qk)[0])

    def test_direction_energy_pythagoras(self):
        # xoá hướng d rồi xoá hướng trực giao: tổng năng lượng xoá
        # bằng năng lượng trong mặt phẳng span hai hướng
        keys = [[F(0), F(0)], [F(0), F(0)]]
        qk = [[F(3), F(4)], [F(1), F(-2)]]
        d1, d2 = [F(1), F(1)], [F(1), F(-1)]
        total = direction_energy_removed(keys, qk, d1) \
            + direction_energy_removed(keys, qk, d2)
        self.assertEqual(total, F(9 + 16 + 1 + 4))

    def test_flip_after_axis_correction_matches(self):
        rng = random.Random(5)
        for _ in range(20):
            keys, q = gen_instance(rng, 16, 10, F(8), F(8))
            qk = quantize_keys(keys, 3)
            for axis in (0, 1, 5, 15):
                self.assertEqual(
                    flip_after_axis_correction(keys, q, qk, axis),
                    evaluate(keys, q, correct_axis(keys, qk, axis))["flip"])


class TestCensusAndLayers(unittest.TestCase):
    def test_census_small_exact_counts(self):
        grid = [F(k, 4) for k in range(-2, 3)]
        q = [F(4), F(1, 2)]
        self.assertEqual(census_small(F(2), 3, q, grid),
                         (15625, 0, 0, 0))
        total, flips, fc0, fc1 = census_small(F(8), 3, q, grid)
        self.assertEqual((total, flips, fc0, fc1), (15625, 2750, 0, 2750))

    def test_centered_relative_error_zero_on_grid(self):
        keys = [[F(1), F(2)], [F(3), F(4)], [F(5), F(6)]]
        self.assertEqual(centered_relative_error(keys, 3), F(0))

    def test_protect_oracle_not_worse(self):
        rng = random.Random(6)
        layers = [gen_instance(rng, 16, 10, F(64) if i == 0 else F(1),
                               F(8) if i == 0 else F(1))
                  for i in range(4)]
        gaps = [protect_evaluation(layers, 3, i)[1] for i in range(4)]
        none_gap = protect_evaluation(layers, 3, None)[1]
        self.assertLessEqual(min(gaps), none_gap)
        self.assertEqual(gaps[0], min(gaps))  # lớp offset lớn đáng bảo vệ nhất

    def test_capacity_arithmetic(self):
        self.assertEqual(capacity_fraction(28), F(56, 57))
        self.assertEqual(capacity_fraction(4), F(8, 9))
        self.assertLess(capacity_fraction(28, protect_keys_only=False),
                        capacity_fraction(28))
        # L càng lớn, tỉ lệ giữ càng tiến về 1
        caps = [capacity_fraction(l) for l in (4, 8, 16, 32, 64)]
        self.assertEqual(caps, sorted(caps))

    def test_gen_instance_deterministic(self):
        a = gen_instance(random.Random(7), 8, 4, F(8), F(8))
        b = gen_instance(random.Random(7), 8, 4, F(8), F(8))
        self.assertEqual(a, b)
        for row in a[0]:
            self.assertLessEqual(abs(row[0] - 8), F(1, 2))


if __name__ == "__main__":
    unittest.main()
