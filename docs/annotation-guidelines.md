# Quy tắc gán nhãn: chuẩn hóa câu hỏi gửi DA-Agent

Bản nháp, 2026-12-15. Áp dụng cho giai đoạn B (thiết kế: `docs/superpowers/specs/2026-12-15-da-queries-normalization-design.md`).
Các ví dụ là câu tự đặt, không phải câu trong bộ dữ liệu.

## Mục tiêu

Viết lại câu hỏi thành **tiếng Việt chuẩn có dấu**, đủ chữ, để một người (hoặc agent) đọc hiểu ngay, **mà không đổi
nghĩa, không đổi bất kỳ con số, mã hay tên riêng nào**. Chỉ sửa chính tả và cách viết, không sửa văn phong hay ngữ pháp.

Nguyên tắc khi phân vân: **giữ nguyên**. Một chữ chưa chuẩn hóa ít hại cho agent hơn một tên hàng bị đổi.

## 1. Sửa

| loại | ví dụ | chuẩn |
|---|---|---|
| teencode, viết tắt kiểu chat | `bnhiu`, `đc`/`dc`, `z`/`zậy`, `ko`/`hok`, `mik`/`mk`, `cko`, `trc`, `hnay`, `hqua` | bao nhiêu, được, vậy, không, mình, cho, trước, hôm nay, hôm qua |
| viết tắt nghiệp vụ (theo từ điển, chọn nghĩa theo ngữ cảnh) | `dthu`, `đh`, `sp`, `ncc`, `ln` | doanh thu, đơn hàng, sản phẩm, nhà cung cấp, lợi nhuận |
| thiếu dấu (một phần hoặc cả câu) | `Thang nay tiem ban duoc may don?` | Tháng này tiệm bán được mấy đơn? |
| biến dạng cố ý | `nhìu`, `nhứt`, `bít`, `jùm`, `kủa`, `trog`, `wán`, `dề` | nhiều, nhất, biết, giùm, của, trong, quán, về |
| gõ sai, kể cả lỗi bộ gõ Telex | `nhta`, `lne`, `tieenf`, `mổi` | nhất, lên, tiền, mỗi |
| kéo dài chữ | `nàoo`, `nhaaa` | nào, nha |
| biến âm, phương ngữ bị biến âm (theo cách ViLexNorm train làm) | `ni`, `hông`/`hong`, `dìa`/`dề`, `gồi`, `zô`/`dô`, `dá` | này, không, về, rồi, vô, giá |
| `th`, `T` chỉ tháng; `Q` chỉ quý | `th7/2025`, `T5/2025`, `Th2`, `th 1/25`, `Q1/2026` | tháng 7/2025, tháng 5/2025, Tháng 2, tháng 1/25, Quý 1/2026 |

- Viết tắt một chữ thành nhiều chữ được phép (`dthu` → `doanh thu`); evaluator xử lý được.
- **Hoa/thường:** chữ đầu của từ được khai triển theo chữ đầu của từ gốc (`Dthu` → `Doanh thu`, `dthu` → `doanh thu`).
  Không tự viết hoa đầu câu nếu câu gốc viết thường. Evaluator phân biệt hoa/thường.
- **`th` / `T` viết hoa hay thường:** đầu câu viết hoa (`Th6/2025 …` → `Tháng 6/2025 …`), giữa câu viết thường
  (`từ T4/2025` → `từ tháng 4/2025`): chữ `T` hoa là thói quen viết tắt, không phải chủ ý viết hoa.
- **Vị trí dấu thanh khi thêm dấu** cho chữ không dấu: kiểu mới (`huy` → `hủy`, `hoa` → `hòa`), như gold ViLexNorm.
  Chữ đã có dấu kiểu cũ (`huỷ`) thì giữ nguyên.
- **`th` / `T` nhập nhằng:** chỉ khai triển thành `tháng` khi theo sau là số tháng (có `/năm` hoặc ngữ cảnh rõ là tháng).
  Theo sau là thứ trong tuần (`T5 tuần trước`, `th 7 vừa rồi` khi nói ngày trong tuần) thì là `thứ`. Không chắc thì giữ.

## 2. Giữ nguyên

| loại | ví dụ |
|---|---|
| mọi con số, số tiền, đơn vị viết tắt sau số | `190k`, `9.300.000đ`, `73.500d`, `1.200đ`, `330ml`, `25W`, `64GB`, `500g` |
| ngày tháng dạng số | `8/26`, `10/25`, `13/03/2026` (chỉ khai triển chữ `th`/`T`/`Q` đứng trước, không đổi phần số) |
| mã, ký hiệu, viết tắt chính thức hoặc tiếng Anh thông dụng | `COD`, `VAT`, `POS`, `GTGT`, `TMĐT`, `STT`, `OA`, `XL`, `D50`, `(M)`, `4G` |
| từ mượn tiếng Anh dùng quen trong bán hàng | `shop`, `size`, `voucher`, `ship`, `topping`, `ad` |
| tên hàng, nhãn hiệu, tên người, tên đường, tên nhóm hàng, kể cả khi viết thiếu dấu | xem mục 3 |
| emoji, dấu câu | giữ nguyên, không thêm dấu chấm hỏi |
| từ khẩu ngữ, từ địa phương có thật (ViLexNorm train giữ nguyên) | `nhiêu tiền` (= bao nhiêu tiền), `bữa nay`, `tiệm`, `mô`, `rứa`, `chi`, `mần`, `huê hồng`, `lãnh`, `vô`, `coi`, `hè`, `ha`, `nè`, `nha` — không đổi văn phong |

Không thêm chữ bị thiếu, không đổi trật tự, không sửa ngữ pháp (`Tổng tiền bán tháng 10/25?` giữ nguyên).

## 3. Tên riêng viết thiếu dấu: giữ nguyên (phương án A)

Ví dụ: `nuoc mam Nam Ngu`, `sua bot so 2`, `duong Nguyen Van Linh`.

- **Phương án A (đã chọn): thêm dấu cho từ tiếng Việt thông thường, giữ nguyên tên riêng.** `nước mắm Nam Ngu`,
  `sữa bột số 2`, `đường Nguyen Van Linh`. Lý do: agent so khớp tên với dữ liệu shop; đoán dấu cho tên riêng có thể ra
  tên không có trong dữ liệu (`Nam Ngủ`?), và evaluator sẽ phạt model đoán đúng nếu nhãn giữ nguyên, hoặc ngược lại.
- Phương án B (không chọn): thêm dấu cho cả tên riêng khi chắc chắn (`Nam Ngư`, `Nguyễn Văn Linh`).

Ranh giới: tên nhóm hàng / loại hàng là danh từ chung (`sữa bột`, `bỉm`, `thuốc kê đơn`) thì thêm dấu; tên thương hiệu,
tên người, tên đường thì theo phương án đã chọn.

**Trong tên một mặt hàng cụ thể** (từ 2026-12-20): chỉ giữ nguyên phần thương hiệu / tên riêng; các từ tiếng Việt thông
thường trong tên (loại hàng, quy cách đóng gói, món) vẫn thêm dấu. Ví dụ tự đặt: `Minacol Extra hop 12 vi x 10 vien` →
`Minacol Extra hộp 12 vỉ x 10 viên`, `banh mi Sen Vang` → `bánh mì Sen Vang`, `ga ran sot cay` → `gà rán sốt cay`.
Lý do: các câu khác trong dữ liệu viết cùng mặt hàng có dấu ở phần quy cách, nên tên có dấu là tên agent sẽ gặp.

## 4. Ghi chú khi gán

- Cột `note`: ghi `khó` cho câu phải suy nghĩ, `gold?` nếu không chắc nhãn đúng, và lý do ngắn. Các câu này được xem lại
  cuối đợt.
- Quy tắc mới phát sinh trong lúc gán: thêm vào tài liệu này (mục "Nhật ký quyết định" bên dưới) **và** sửa lại các câu đã
  gán trước đó theo quy tắc mới.

## Nhật ký quyết định

| ngày | quyết định |
|---|---|
| 2026-12-15 | bản nháp đầu |
| 2026-12-15 | tên riêng viết thiếu dấu: phương án A (giữ nguyên) |
| 2026-12-15 | `Q1/2026` → `Quý 1/2026` như `th`/`T` (bản nháp đầu ghi giữ nguyên `Q3/2025`) |
| 2026-12-15 | `T`/`th` đầu câu viết hoa, giữa câu viết thường; thêm dấu theo kiểu mới (`hủy`), dấu kiểu cũ có sẵn giữ nguyên |
| 2026-12-15 | phương ngữ theo ViLexNorm train: từ địa phương có thật giữ nguyên (`mô`, `rứa`, `chi`, `mần`), biến âm thì sửa (`ni`, `hông`, `dìa`). Bản nháp đầu ghi sai `mô → nào`, `rứa → vậy`, `chi → gì` |
| 2026-12-15 | sau khi gán dev: xác nhận giữ `mô` (không đổi thành `nào`) dù đọc tự nhiên muốn sửa; ViLexNorm train giữ `mô` 10/10 lần |
| 2026-12-20 | khi duyệt test: trong tên mặt hàng, giữ phần thương hiệu / tên riêng, thêm dấu cho từ chung (`hộp`, `viên`, `gói`, `bánh`, `sữa đặc`); sửa theo đó 7 câu test và 1 câu dev. Từ địa phương có thật vẫn giữ (`mô`, `rứa`, `mần`, `chừ`, `bây chừ`), như dev |
