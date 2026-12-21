# Giai đoạn B: chuẩn hóa câu hỏi gửi DA-Agent (thiết kế)

Ngày: 2026-12-15. Thay cho "Tuần B1–B2" trong `PLAN-vilexnorm.md`: thay vì tự gom bình luận kinh doanh trên mạng, dùng
câu hỏi thật mà người dùng gõ cho một agent phân tích dữ liệu bán hàng (DA-Agent).

## Câu hỏi

1. Model giai đoạn A (train trên ViLexNorm) chuẩn hóa câu hỏi nghiệp vụ tốt đến đâu, và sửa quá tay (tên hàng, mã,
   đơn vị) bao nhiêu?
2. Từ điển ngành đưa vào prompt (không train lại) sửa được bao nhiêu, nhất là viết tắt nhập nhằng (`th` = tháng/thứ,
   `đh` = đơn hàng/đồng hồ, `ck` = chuyển khoản/chiết khấu)?
3. Chuẩn hóa trước khi đưa câu cho DA-Agent có làm agent trả lời đúng hơn không? (đánh giá đầu–cuối)

## Dữ liệu

Nguồn: bộ câu hỏi "DataMate" của một cuộc thi mà người dùng đang tham gia, đặt ở `data/new/` (không commit; `data/`
nằm trong `.gitignore`).

| bộ | dùng? | lý do |
|---|---|---|
| `dataset1` (public test, 1000 câu, 14 business `dev_001`–`dev_014`, có đáp án) | có | |
| `dataset2` (private test của cuộc thi, 500 câu) | **không, vào bất cứ việc gì** | không train, không dev, không test, không lấy từ cho từ điển |

Chia `dataset1` theo **business** (các câu của một shop có cùng mẫu, chia theo câu sẽ rò rỉ). Danh sách business xáo
bằng `random.Random(0).shuffle(sorted(ids))`, lấy dần vào test đến khi đủ ≥ 550 câu:

| phần | business | số câu | dùng để |
|---|---|---|---|
| **test** | dev_002, dev_003, dev_004, dev_006, dev_008, dev_010, dev_011, dev_012 | 625 | gán nhãn **toàn bộ**; ERR + đánh giá agent; chạy mỗi cấu hình cuối đúng một lần |
| **dev** | dev_001, dev_005, dev_007, dev_009, dev_013, dev_014 | 375 | 100 câu ngẫu nhiên (seed 0) gán nhãn để chỉnh prompt / từ điển; 275 câu còn lại làm nguồn dữ liệu tổng hợp |

Gán nhãn toàn bộ 625 câu test thay vì lọc "câu có lỗi": bộ lọc chỉ bắt được teencode đã biết, nên tập đã lọc sẽ
nghiêng về những gì model sẵn giỏi. Toàn bộ tập cũng cho số câu sạch đủ lớn để đo sửa quá tay (ViLexNorm không đo được
vì câu nào cũng có lỗi). Khoảng 625 × 12.5 ≈ 7.800 token, nên khoảng tin cậy ERR hẹp hơn ViLexNorm dev.

**Từ điển chỉ được xây từ:** câu của business dev, rulebook của dataset1, và hiểu biết chung về viết tắt kinh doanh.
Không đọc câu test để thêm mục từ điển. Độ phủ của từ điển trên test (bao nhiêu viết tắt trong test có trong từ điển) là
một kết quả cần báo cáo, không phải thứ để tối ưu.

**Không commit nguyên văn câu hỏi** (của cuộc thi): ví dụ trong tài liệu là câu tự đặt. `results/` của giai đoạn B
chỉ chứa metric và config; prediction nằm ở `data/` hoặc `outputs/`.

## Gán nhãn

- Quy tắc: `docs/annotation-guidelines.md`. Từ điển: `domains/ban_hang.yaml`.
- **Nháp do Claude viết** theo quy tắc, người dùng duyệt từng câu trong CSV (`id, business_id, original, draft, gold,
  note`). Không dùng Gemma (model đang được đánh giá) để viết nháp: người duyệt dễ giữ lại những chỗ "nghe cũng được"
  của nháp, nên nhãn sẽ nghiêng về model viết nháp.
- Hệ quả: **Claude không được làm baseline** trong bảng kết quả. Hàng "LLM lớn zero-shot + từ điển" (nếu có) dùng model
  của hãng khác.
- **Chỉ một người gán nhãn, mọi câu đều có nháp** (`dev.csv` 100 câu, `test.csv` 625 câu; người gán sửa cột `gold`
  rồi đặt `done` = 1).
  - Thứ tự: `dev.csv` trước (cần cho bước chọn cấu hình), `test.csv` gán song song trong lúc chạy dev.
  - **Nhãn test khóa trước khi chạy test**: mọi câu `done` = 1 trước khi chạy cấu hình nào trên test, và không sửa
    gold sau khi đã xem output test của model (nếu không, nhãn sẽ nghiêng về model). Sửa nhãn sau đó chỉ khi phát
    hiện lỗi gán rõ ràng, ghi lại câu nào và lý do.
  - Bản nháp trước có 50 câu test gán mù để đo mức bị nháp kéo theo; người dùng bỏ bước này (15/12/2026) để kịp tiến
    độ. Vì vậy độ tin cậy của nhãn chưa được đo; README ghi rõ: nhãn do một người gán, duyệt từ nháp của Claude,
    chưa đo độ đồng thuận.

## Thí nghiệm

Chọn cấu hình trên 100 câu dev; test chạy một lần cho mỗi cấu hình cuối. Model: Gemma-4-E2B r16 (demo) và Gemma-4-E4B
r16 (tốt nhất), seed 42; cấu hình cuối chạy 3 seed nếu có train.

| # | cấu hình | train thêm? |
|---|---|---|
| 0 | giữ nguyên câu (LAI) | |
| 1 | model giai đoạn A, ô từ điển trống | không |
| 2 | model giai đoạn A, có từ điển trong prompt | không |
| 3 | train thêm dữ liệu tổng hợp nghiệp vụ, không từ điển | có |
| 4 | train thêm dữ liệu tổng hợp nghiệp vụ, có từ điển | có |

Cài đặt cấu hình 1–2 (`vlnorm.da_eval`, notebook `notebooks/kaggle_da.ipynb`):
- Ô `Từ điển:` chỉ chứa các mục có viết tắt xuất hiện trong câu, dạng `dt = doanh thu / điện thoại; th = tháng / thứ`
  (nghĩa hay gặp đứng trước). Câu không khớp mục nào nhận `(không có)` y như lúc train, nên cấu hình 1 và 2 chỉ khác
  nhau ở các câu có khớp (54/100 câu dev). Token khớp khóa cụ thể nhất: `T5/2025` → `t5`, `th7` → `th`.
- `postprocess` dùng ngưỡng độ dài 2,0 thay cho 1,5: mở rộng viết tắt làm chính gold dài 1,6 lần ở 3/100 câu dev,
  ngưỡng 1,5 sẽ trả về câu gốc cho output đúng. Output thô được lưu nên đổi ngưỡng chỉ cần chấm lại.
- Từ điển xây từ chính các business dev, nên mức cải thiện nhờ từ điển trên dev là lạc quan; con số thật là test.

Cấu hình 1–2 làm trước; 3–4 chỉ làm nếu 1–2 cho thấy còn chỗ cải thiện (luật dừng đặt trước khi chạy cấu hình 2 trên test).

### Kết quả dev cấu hình 1–2 (seed 42, 2026-12-15)

Từ điển giúp cả hai model: E2B 0,607 → 0,704, E4B 0,647 → 0,743 (paired bootstrap +0,097, CI không chứa 0). Viết
tắt một nghĩa gần như hết lỗi (95–98%). Lỗi còn lại của E4B có từ điển (85 token): **61 token nằm ở 19 câu viết
không dấu toàn bộ** (ERR 0,66 so với 0,84 ở câu có dấu; sai kiểu `ban → bạn` thay vì `bán`, `dem → đêm` thay vì `đếm`),
khoảng 10 token là `T`/`Th` + tháng/năm hiểu thành "thứ" hoặc để nguyên. → còn chỗ cải thiện, làm cấu hình 3–4.

### Cấu hình 3–4: dữ liệu và luật quyết định (đặt 2026-12-16, trước mọi lần chạy trên test)

**Dữ liệu tổng hợp** (`python -m vlnorm.da_synth`), chỉ từ ViLexNorm train, câu của business dev (trừ 100 câu dev
đã gán) và rulebook:
- S1: 1500 câu ViLexNorm train bỏ dấu toàn bộ ở phía `original`, giữ nguyên `normalized` (nhãn luôn đúng).
- S2: câu hỏi nghiệp vụ **sạch** lấy tự động trong 275 câu chưa gán của business dev, thay cho câu sinh từ mẫu viết tay.
  Câu sạch = có dấu và mọi từ là từ thật (có trong phía normalized của train ≥ 3 lần hoặc trong rulebook, train sửa
  nó < 30% số lần gặp, không phải khóa từ điển); trên 100 câu dev đã gán, mọi câu lọt bộ lọc đều thật sự sạch (19/19).
  Bỏ câu gần trùng câu dev (độ trùng từ, bỏ dấu, ≥ 0,5) để dev không bị thổi phồng vì model đã thấy câu gần giống:
  71 câu sạch → 45 câu. Mỗi câu: 1 bản giữ nguyên + tối đa 5 bản nhiễu (viết tắt ngược theo từ điển, rồi bỏ dấu toàn
  câu hoặc teencode theo bảng biến thể của train, augment v2a). Tổng S2: 270 dòng, 152 dòng có ô từ điển.
- Câu hỏi của S2 vẫn cùng business với dev (khác câu), nên dev vẫn hơi lạc quan cho cấu hình 3–4; test thì không.
- Không dùng nháp của Claude làm nhãn train: nhãn test cũng đi từ nháp Claude, train trên đó sẽ làm model học phong
  cách nháp và thổi phồng điểm test.

**Train:** Gemma-4-E2B r16 từ model gốc, ViLexNorm train + S1 + S2, cùng công thức giai đoạn A (2 epoch trên toàn bộ dữ liệu; notebook `notebooks/kaggle_da_train.ipynb`). Cấu hình 4: ô từ điển
của câu S2 điền như lúc suy luận; cấu hình 3: luôn trống. Làm cấu hình 4 trước; cấu hình 3 chỉ là ablation khi 4 đạt.

**Luật** (so với cấu hình 2 như đã chạy: không thêm luật viết tay cho `T`/`Th` ngày tháng; mọi số trên 100 câu dev):
1. Sàng lọc seed 42: ERR(4) − ERR(2) ≥ +0,03 thì train thêm seed 43, 44; không đạt thì dừng, cấu hình 2 là cuối.
2. Chọn cấu hình 4 làm hệ thống đề xuất nếu cả ba điều kiện đều đúng, trung bình 3 seed (cấu hình 2 cũng chạy với
   adapter giai đoạn A seed 43, 44 để so cùng seed):
   - ERR(4) − ERR(2) ≥ +0,03;
   - ERR trên ViLexNorm dev ≥ 0,7903 − 0,010 (không quên kỹ năng giai đoạn A);
   - số token sửa quá tay trên câu sạch ≤ của cấu hình 2 + 5.
3. E4B chỉ train cấu hình 4 nếu E2B được chọn.
4. Trên test báo cáo mọi cấu hình đã chạy (1, 2, và 4 nếu có train), không chỉ cấu hình được chọn. Test chỉ chạy khi
   `test.csv` đã `done` hết; sau đó không chỉnh từ điển, prompt hay ngưỡng nữa.

**Kết quả sàng lọc seed 42** (`notebooks/kaggle_da_train.ipynb`, 2026-12-16): **đạt** → train seed 43, 44
(`notebooks/kaggle_da_train_seeds.ipynb`, cùng file `da_s42.jsonl`, chỉ đổi seed train).
- Cấu hình 4 ERR 0,861 [0,75; 0,94] so với cấu hình 2 0,704: +0,157 [+0,082; +0,234] (paired bootstrap 2000 vòng).
- Phần tăng nằm đúng chỗ dữ liệu tổng hợp nhắm tới: token cần sửa trong 19 câu không dấu đúng 114 → 152/181;
  viết tắt có trong từ điển 68 → 79/81 (nhập nhằng như `T`/`Th` 64% → 94%); token khác 60 → 65/69.
- Phần tăng không dồn vào câu dev giống câu nguồn S2: chia theo độ trùng từ với câu S2 gần nhất, câu trùng < 0,3
  tăng 24 token, 0,3–0,4 tăng 18, 0,4–0,5 tăng 9, ≥ 0,5 (3 câu) tăng 1.
- ViLexNorm dev 0,7959 (giai đoạn A seed 42: 0,7860) — không quên. Sửa quá tay câu sạch 2 token, bằng cấu hình 2.
- Train 1268 bước (2 epoch trên 10142 câu), 1,36 giờ trên T4; chạy lại cấu hình 1–2 seed 42 ra đúng ERR cũ.
- Cấu hình 1 / 2 seed 43: 0,601 / 0,695; seed 44: 0,653 / 0,680 (trung bình 3 seed cấu hình 2: 0,693).

**Kết quả bước 2, trung bình 3 seed** (`notebooks/kaggle_da_train_seeds.ipynb`, 2026-12-17): **chọn cấu hình 4**
(E2B). Điều 3 chỉ *cho phép* train E4B; quyết định 2026-12-17 là **không train E4B và không chạy cấu hình 3**, dừng
train ở đây. Hệ thống đề xuất: E2B cấu hình 4 (cũng hợp với demo nhỏ). Trên test chạy cấu hình 1, 2 và 4 của E2B
(3 seed), cộng cấu hình 1–2 của E4B seed 42 (đã chạy trên dev), như điều 4.

| seed | cấu hình 1 | cấu hình 2 | cấu hình 4 | 4 − 2 (paired bootstrap, CI 95%) | ViLexNorm dev (A → 4) | quá tay câu sạch (2 → 4) |
|---|---|---|---|---|---|---|
| 42 | 0,607 | 0,704 | 0,861 | +0,157 [+0,082; +0,234] | 0,786 → 0,796 | 2 → 2 |
| 43 | 0,601 | 0,695 | 0,867 | +0,172 [+0,088; +0,250] | 0,784 → 0,793 | 2 → 4 |
| 44 | 0,653 | 0,680 | 0,867 | +0,187 [+0,054; +0,302] | 0,801 → 0,801 | 2 → 1 |
| **TB ± std** | 0,620 ± 0,028 | 0,693 ± 0,012 | **0,865 ± 0,004** | **+0,172** | 0,790 → **0,797 ± 0,004** | 2,0 → 2,3 |

- Ba điều kiện đều đạt: +0,172 ≥ +0,03; 0,797 ≥ 0,7803; 2,3 ≤ 2,0 + 5.
- Cấu hình 4 ổn định giữa các seed hơn hẳn (std 0,004 so với 0,012). P 0,886, R 0,900; viết tắt nhập nhằng đúng 94% ở
  cả 3 seed.
- Sửa quá tay trên mọi câu tăng 7,7 → 11,7 token (cộng 3 seed: 23 → 35). Phần tăng chủ yếu là `huỷ → hủy` (4 → 8 lần,
  chỉ khác vị trí dấu thanh) và tên riêng không dấu được thêm dấu (`Ong`, `Sua`, `Tho`, `dac`), điều mà quy tắc gán nhãn
  giữ nguyên.

**Chấm lại dev sau khi sửa 1 nhãn (2026-12-20).** Lúc duyệt test có thêm quy tắc cho tên mặt hàng (giữ thương hiệu,
thêm dấu cho từ chung; `docs/annotation-guidelines.md`, nhật ký 2026-12-20), nên 1 câu dev được sửa theo
(`Sua dac Ong Tho` → `Sữa đặc Ong Tho`). Mọi run dev được chấm lại bằng `da_eval score` (không sinh lại; metrics mang
sha256 sheet mới, config vẫn ghi sheet lúc chạy). Kết luận không đổi: cấu hình 1 / 2 / 4 trung bình 3 seed
0,620 / 0,693 / **0,871 ± 0,005**, 4 − 2 = +0,178 (từng seed +0,159 / +0,183 / +0,192, CI đều không chứa 0); từ điển
E2B / E4B seed 42 +0,099 / +0,096; sửa quá tay câu sạch không đổi.

**Khóa test (2026-12-20).** `test.csv` 625 câu, `done` hết, sha256 `0d0e282f0c59…`. Người gán sửa nháp ở 9 câu; sau khi
đối chiếu quy tắc: 4 câu đổi từ địa phương (`mô`, `rứa`, `mần`, `chừ`) được trả về nháp (quy tắc giữ như ViLexNorm),
5 câu tên mặt hàng giữ cách sửa của người gán và thành quy tắc mới, áp thêm cho 2 câu test. Từ đây không sửa gold test.
Dev sau khi sửa: sha256 `46020572023c…`.

**Kết quả test (chạy một lần, 2026-12-21).** `notebooks/kaggle_da_test.ipynb`. Mọi run đều dùng sheet `0d0e282f0c59…`,
từ điển `aeb6735686c2…`, đủ 625 câu và không câu nào phải sinh lại. Các con số này chỉ dùng để báo cáo, không dùng để
chọn cấu hình nào nữa.

| E2B | cấu hình 1 | cấu hình 2 | cấu hình 4 | 4 − 2 (paired bootstrap, CI 95%) | 2 − 1 |
|---|---|---|---|---|---|
| seed 42 | 0,637 | 0,720 | 0,876 | +0,155 [+0,125; +0,187] | +0,083 |
| seed 43 | 0,647 | 0,690 | 0,892 | +0,202 [+0,172; +0,231] | +0,043 |
| seed 44 | 0,625 | 0,701 | 0,881 | +0,179 [+0,150; +0,207] | +0,076 |
| **test TB ± std** | 0,636 ± 0,011 | 0,704 ± 0,015 | **0,883 ± 0,008** | **+0,179** | +0,067 |
| dev TB (để đối chiếu) | 0,620 | 0,693 | 0,871 | +0,178 | +0,073 |

- Thứ tự và khoảng cách giữa các cấu hình trên test giữ đúng như trên dev. Cả ba cấu hình đều cao hơn dev khoảng 0,01;
  test có 625 câu nên CI hẹp hơn nhiều so với dev 100 câu.
- Từ điển chỉ được dựng từ các business của dev, nên lợi ích của nó trên test là con số không lạc quan. Lợi ích đó
  (+0,067) gần bằng trên dev (+0,073). E4B seed 42 trên test: cấu hình 1 0,720, cấu hình 2 0,787 (+0,066).
- Cấu hình 4 so với cấu hình 2, trung bình 3 seed: P 0,824 → 0,895, R 0,721 → 0,913. ERR trên nhóm câu có lỗi
  0,709 → 0,887. Viết tắt nhập nhằng đúng 50% → 88%, viết tắt không nhập nhằng 92% → 98%.
- Sửa quá tay: số câu sạch bị sửa (trên 197 câu) không đổi (trung bình 10,3 → 10,0). Tổng số token sửa quá tay trên mọi
  câu tăng từ 37 lên 65; phần tăng nằm ở các câu có lỗi, đúng xu hướng đã thấy trên dev.
- ViLexNorm test, adapter cấu hình 4 so với giai đoạn A (cùng seed): 0,8075 ± 0,0054 so với 0,8091 ± 0,0022. Chênh lệch
  từng seed là 0,000 / −0,006 / +0,001, CI đều chứa 0, nên không thấy quên kỹ năng giai đoạn A.

Metric:
- ERR, P, R bằng evaluator hiện có (`metrics.score`), trên cả 625 câu và riêng câu có lỗi / câu sạch.
- Sửa quá tay trên câu sạch (số token), và số câu đổi tên hàng / mã / số (đếm tay trên các câu bị sửa quá tay).
- Độ chính xác trên viết tắt nhập nhằng (danh sách viết tắt nhập nhằng cố định trong từ điển trước khi chạy).
- ERR trên ViLexNorm test cho các cấu hình có train thêm (có quên kỹ năng giai đoạn A không).
- **Đầu–cuối:** độ chính xác của DA-Agent trên 625 câu test, câu gốc so với câu đã chuẩn hóa (cấu hình tốt nhất),
  paired bootstrap; báo riêng nhóm câu có lỗi. Không cần nhãn chuẩn hóa cho phép đo này.

## Lưu ý license

Model train trên ViLexNorm theo CC BY-NC-SA 4.0 (phi thương mại). Nếu cuộc thi có giải thưởng hoặc là hoạt động thương
mại, kiểm tra điều khoản trước khi dùng VietNorm trong bài nộp; thí nghiệm nghiên cứu trong repo này không bị ảnh hưởng.
