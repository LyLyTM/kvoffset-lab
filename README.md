# kvoffset-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của **lỗi lượng tử hoá KV cache nằm ở hướng offset
chung của key** và câu hỏi: *vì sao gỡ một phần rất nhỏ năng lượng lỗi lại
cứu được attention, còn sửa ngẫu nhiên cùng năng lượng thì không?* Lấy cảm
hứng từ abstract của arXiv:2612.38796 — *Locating the Errors That Matter in
a Quantized KV Cache* (Wei Song, Hongzhe Zhang, Yanming Zhu, Hui Tian,
Jie Hao, Yuxin Cao, nộp 23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống/số liệu của tác giả
> (accuracy 6% → 89% khi gỡ lỗi dọc offset chỉ chiếm 5,44% năng lượng lỗi,
> sửa ngẫu nhiên cùng năng lượng đạt 5,3%, bảo vệ key lớp đầu giữ 98,25%
> dung lượng FP8 — là khẳng định của tác giả, chưa tái lập). Nó tự định
> nghĩa một mô hình nhỏ mà mọi đại lượng đều tính exact, để soi cơ chế.

## Mô hình

- Mỗi key `k_i = m·e_0 + u_i`: offset chung `m` trên trục 0 cộng phần
  centered `u_i` nhỏ (`u_i0 ∈ [-1/2, 1/2]`, các toạ độ khác trải rộng hơn).
  Query `q` có thành phần `q_0` — độ thẳng hàng với hướng offset.
- Logit exact `s_i = q·k_i`. Hạng tử `q_0·m` chung mọi token nên **triệt
  tiêu trong hiệu logit (gap) và argmax**: attention exact không thấy offset.
- Lượng tử hoá floating-point `p` bit mantissa (FP8 E4M3: `p=3`, E5M2:
  `p=2`): trong binade `[2^e, 2^(e+1))` bước lưới `2^(e-p)`, làm tròn nửa
  xa 0. Offset lớn đẩy toạ độ trục 0 vào binade cao → bước thô → sai số
  làm tròn trục 0 **khác nhau từng token**, không còn triệt tiêu trong gap.
- Thước đo exact: argmax có lật không, méo gap, đảo thứ hạng, năng lượng
  lỗi theo trục. Không dùng softmax (siêu việt); argmax/gap là phần quyết
  định mà softmax khuếch đại.
- Sửa lỗi: đặt lại exact một trục, hoặc xoá thành phần lỗi dọc một hướng
  (chiếu trực giao). Bảo vệ lớp: giữ key một lớp exact, các lớp còn lại
  lượng tử hoá. Centered: trừ offset trước khi lượng tử hoá, cộng lại exact
  (offset lưu riêng một lần).

## Phát hiện chính (benchmark 9 bảng, ~79 giây)

- **Offset triệt tiêu exact, méo lượng tử hoá bão hoà chứ không tăng vô
  hạn**: gap exact bất biến theo `m` mọi instance; flip tăng 2/60 (`m=0`)
  → 34/60 (`m=12`, bước trục 0 = 1) rồi **giảm xuống 27/60 và đứng yên từ
  `m=16` tới `m=128`** — khi bước ≥ 2, mọi `u_i0 ∈ [-1/2,1/2]` làm tròn về
  đúng `m`: thông tin trục 0 bị xoá sạch, méo gap bão hoà 5,827. Xoá một
  phần (chia token thành hai cụm lưới) tệ hơn xoá sạch.
- **Năng lượng lỗi nói dối theo chiều**: ở `d=64`, trục offset chỉ chiếm
  **6,80% năng lượng lỗi** nhưng sửa trục đó cắt flip **24/80 → 1/80**,
  còn sửa một trục ngẫu nhiên khác (trung bình mọi trục) giữ nguyên
  **24,0/80** — ở `d=8` còn tệ hơn không sửa (43,6 so 43). Tỉ phần năng
  lượng trục 0 giảm theo `d` (37,96% → 6,80%) trong khi vai trò quyết
  định không giảm tương ứng.
- **Độ thẳng hàng của query mới là biến quyết định**: cùng một tập key,
  cùng 6,80% năng lượng trục 0, flip đi 0/80 (`q_0 ≤ 1/2`) → 3 → 8 → 15 →
  24 → 37/80 (`q_0 = 16`). `q_0 = 0` thì lỗi offset vô hình hoàn toàn dù
  năng lượng lỗi nguyên vẹn.
- **Thêm bit mantissa không cứu được khi đã xoá sạch**: tại `m=32`, FP
  `p=2, 3, 4` cho cùng 31/60 flip (bước trục 0 đều ≥ 2, xoá sạch `u_i0`);
  `p=7` còn 10/60, `p=10` (FP16) 0/60. Lưới đều INT8 theo range thắng FP8
  ở đây (7/60, bước 1/4 đều mọi trục) nhưng **centered `p=3` thắng tất cả:
  0/60 flip, méo gap 0,323** — lưu offset riêng một lần rẻ hơn tăng độ
  chính xác mọi key.
- **Offset nằm đúng trên lưới tệ hơn nằm nửa bước**: `m` nguyên (trên lưới,
  bước 1) flip 34/60 với chỉ 1,32 giá trị trục 0 phân biệt/16 token; `m`
  nửa bước (8,5; 9,5) flip 20/60 với đúng 2,00 giá trị — dấu của `u_i0`
  còn sống dưới dạng hai cụm. Tại biên binade `m=8`, lưới bất đối xứng
  (bước 1/2 phía dưới, 1 phía trên) cho 2,32 giá trị, flip 30/60.
- **Bảo vệ lớp đầu = oracle, tiêu chí lỗi tương đối chọn sai lớp**: 8 lớp,
  lớp 0 offset lớn, các lớp sau lỗi tương đối centered lớn hơn — tiêu chí
  "lớp lỗi tương đối lớn nhất" chỉ chọn lớp 0 trong 3/40 bộ, tổng flip
  35/320; bảo vệ lớp 0 cho 7/320, **bằng đúng oracle chọn lớp tốt nhất
  theo méo gap**, và méo gap tổng giảm gần nửa (10,948 → 5,601).
- **Dung lượng là số học thuần**: bảo vệ key một lớp ở FP16 (value vẫn
  FP8) giữ `2L/(2L+1)` dung lượng; `L=28` cho **56/57 = 98,2456%** —
  khớp con số 98,25% trong abstract, và 512 byte/token thêm tương ứng
  chiều key–value 512 × (2−1) byte (đối chiếu số học, chưa tái lập hệ thống).
- **Margin lớn không miễn nhiễm**: flip 65,79% khi margin < 1/2 nhưng vẫn
  15,38% khi margin ≥ 4, và không đơn điệu theo margin (61,90% ở
  [1,2)) vì margin lớn thường đến từ `u_i0` cực trị — đúng phần bị xoá.
  Cận méo gap `Σ_j |q_j|·step_j` đúng 200/200 instance.
- **Census liệt kê toàn bộ** (`d=2, T=3`, 15.625 cấu hình): flip 0% tới
  `m=2`, 9,60% (`m=4`), 17,60% (`m=8`), 56,00% (`m=16`); sửa trục 0 cứu
  **mọi** ca, sửa trục 1 cứu **không ca nào**. Sửa hướng chéo trục0+1 xoá
  7,99% năng lượng nhưng flip còn 19/60, so trục offset xoá 12,85% còn
  2/60 và trục 1 xoá 2,81% còn 27/60 (không sửa: 27/60).

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test
python3 -m benchmarks.bench             # 9 bảng, ~79 giây
```

## Giới hạn

Chỉ đọc abstract; không tái lập Qwen2.5-7B, FP8 thật (không subnormal,
không tràn, không scale theo block/token), vLLM hay KeepL0. Offset đặt
trên một trục duy nhất và query thẳng hàng với nó là giả định tường minh
của mô hình — bảng 3 cho thấy kết luận phụ thuộc mạnh vào giả định đó.
Instance seeded là lấy mẫu xác định (seed cố định, số exact từng instance),
chỉ bảng 9 là liệt kê toàn bộ. Argmax/gap thay softmax nên không nói về
phân phối attention mềm hay accuracy tác vụ.

## English summary

Exact rational toy model of quantized KV-cache errors along a shared key
offset, inspired by the abstract of arXiv:2612.38796 (not a reproduction).
Keys are a large shared offset plus small centered parts; the offset
cancels exactly in attention logit gaps, but FP-grid rounding at the
offset's binade makes per-token errors that do not cancel. Findings: the
offset axis holds only 6.80% of error energy at d=64 yet correcting it
cuts argmax flips 24/80 → 1/80 while correcting a random axis changes
nothing; query–offset alignment, not error energy, is the deciding
variable; distortion saturates once the grid step erases the centered
part entirely (partial erasure is worse than total); on-grid offsets are
worse than half-step offsets; protecting the first layer matches the
oracle while the largest-centered-relative-error criterion picks it only
3/40 times; protecting one layer's keys retains exactly 2L/(2L+1) of FP8
capacity (56/57 = 98.2456% at L=28); a full census (15,625 configs) shows
axis-0 correction rescues every flip and axis-1 correction none.

MIT License.
