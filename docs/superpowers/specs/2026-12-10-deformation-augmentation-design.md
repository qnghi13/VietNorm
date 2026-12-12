# Thiết kế: dữ liệu train tổng hợp nhắm vào lỗi biến dạng chữ (Task 9, mở rộng)

## Mục đích và lý do

Khi đánh nhãn tay 100 câu lỗi trên dev của Qwen2.5-7B QLoRA (s42), nhóm `bien_dang` là nhóm lỗi thật lớn nhất, chiếm 24% token sai. Model gặp kiểu viết **chưa có trong train** (`sin→xin`, `zỗi→dỗi`, `coai→coi`, `thăn→thân`, `Gồy→Rồi`, `chớttttt→chết`) thì có hai cách sai:

- đoán ra một chữ có thật nhưng sai nghĩa (`sin → sinh`);
- không dám sửa, giữ nguyên chữ gốc.

Ta sinh thêm các cặp `(câu bị làm biến dạng, câu chuẩn)` từ chính tập train, để model gặp nhiều kiểu viết mới hơn. Đây là Task 9 của plan phase A, có hai điểm khác:

- thêm **luật biến dạng** sinh ra được kiểu viết mới, vì từ điển biến thể của Task 9 chỉ chép lại kiểu viết model đã thấy;
- giữ nguyên **tổng số bước train**, để so công bằng.

**Thành công** là ERR dev của Gemma-4-E2B có dữ liệu tổng hợp cao hơn run không có, và chênh lệch có ý nghĩa thống kê (bootstrap ghép cặp, CI 95% không chứa 0). Số lỗi ở token **lạ** (`need_familiarity["la"]` trong `error_report`) phải giảm.

## Mục tiêu / không phải mục tiêu / phản mục tiêu

- **Mục tiêu:**
  - module `augment.py` có các loại nhiễu bật/tắt được và chạy tất định theo seed;
  - script tạo file JSONL;
  - báo cáo mỗi luật khớp bao nhiêu cặp sửa thật trong train;
  - cờ `--max_steps` cho `train_lora`;
  - notebook Kaggle chạy thử nghiệm.
- **Không phải mục tiêu:**
  - nguồn văn bản ngoài (Wikipedia: plan có nhắc, để sau nếu train_gold có tác dụng);
  - tập dev bỏ dấu 100%;
  - tỉ lệ 1:3;
  - nhiễu theo ngành (phase B).
- **Phản mục tiêu (thất bại dù code chạy):**
  - dùng dev hoặc test để dựng luật, từ điển hay chọn câu nguồn;
  - sinh kiểu viết không ai dùng, làm model "sửa quá tay" từ đúng (`sua_qua_tay` tăng);
  - làm sai đáp án: câu chuẩn của cặp tổng hợp phải đúng là `normalized` của câu train gốc;
  - so với baseline mà khác số bước train.

## Ràng buộc

- **Chỉ dùng train.** Từ điển biến thể, thống kê độ khớp của luật và câu nguồn đều lấy từ `load_split("train")`.
- **Định dạng đầu ra** là JSONL `{"original", "normalized"}`, đọc bằng `train_lora.read_extra` qua cờ `--extra_train` (đã có).
- **Prompt, bộ chấm và cách sinh dự đoán giữ nguyên**, để so được với các run đã có.
- `data/` không được commit. File tổng hợp tạo lại được hoàn toàn từ seed, nên notebook Kaggle tự sinh lại (chỉ cần CPU, vài giây), không cần tải lên.
- Code mới có comment và docstring tiếng Việt, theo phong cách repo.

## Các cách đã cân nhắc

1. **Task 9 nguyên bản:** từ điển biến thể học từ train, bỏ dấu, lặp ký tự, chèn dấu chấm. Dễ làm và sát dữ liệu. Nhưng từ điển chỉ chép lại kiểu viết đã có trong train, mà model đã học, nên gần như không giúp với kiểu viết mới.
2. **Chỉ luật biến dạng:** nhắm trúng `bien_dang`, nhưng dễ sinh kiểu viết không ai dùng và bỏ qua viết tắt.
3. **Gộp 1 và 2 (đã chọn):**
   - mỗi loại nhiễu có công tắc riêng, nên sau này tách được loại nào có tác dụng;
   - mỗi luật được đối chiếu với các cặp sửa thật trong train, luật không khớp thì bỏ, luật khớp nhiều thì được chọn nhiều hơn.

   Người dùng chọn cách 3, tỉ lệ 1:1, giữ nguyên số bước.

## Thiết kế

### 1. Cách làm nhiễu: áp lên câu `original`, chỉ đổi token mà gold giữ nguyên

Mỗi câu train sinh **một** cặp tổng hợp, tổng 8372 cặp (tỉ lệ 1:1). Cách sinh:

- Lấy `original` của câu train, gióng với `normalized` bằng `token_outputs`.
- Chỉ token có `token_outputs(original, normalized)[i] == tokenize(original)[i]` (gold giữ nguyên) mới được làm nhiễu. Token gold đã sửa giữ nguyên nhiễu thật của nó.
- `normalized` của cặp tổng hợp **chính là** `normalized` của câu gốc. Không ghép lại câu từ các token, nên đáp án luôn đúng.
- Một token đủ điều kiện mới được làm nhiễu (`is_vietnamese_syllable`): chỉ gồm chữ cái tiếng Việt, đứng một mình hoặc dính dấu câu ở đầu hoặc cuối. Dấu câu được tách ra rồi gắn lại nguyên vẹn. Không đụng số, URL, emoticon, hashtag, @mention và từ tiếng Anh. Từ tiếng Anh nhận ra theo cấu trúc âm tiết: không khớp mẫu phụ âm đầu + vần tiếng Việt, ví dụ `concert`, `livestreams`.
- Mỗi token đủ điều kiện bị làm nhiễu với xác suất `p_token` (mặc định 0.15, xấp xỉ tỉ lệ token cần sửa trong dữ liệu thật, khoảng 16%). Câu không có token nào bị đổi thì ép đổi một token ngẫu nhiên. Câu không có token đủ điều kiện thì bỏ, không sinh cặp.

### 2. Các loại nhiễu (mỗi loại một công tắc, chọn theo trọng số)

Khi một token bị chọn, bốc **một** loại nhiễu theo trọng số rồi áp. Nếu kết quả trùng token cũ, bốc lại tối đa 5 lần, sau đó bỏ qua token đó.

| Loại | Ví dụ (chuẩn → nhiễu) | Nguồn |
|---|---|---|
| `lexicon`: kiểu viết đã gặp trong train | `không → k`, `rồi → r`, `được → đc` | Task 9: `build_variant_lexicon(train)`, đoạn 1-1 mà token gốc khác gold. Bốc theo tần suất. Chỉ giữ kiểu viết mà train sửa ≥30% số lần nó xuất hiện, để loại các chỗ người gán nhãn viết lại câu (`là → thì`), không phải sửa chính tả (bổ sung sau review). |
| `rule`: luật biến dạng (bảng dưới) | `xin → sin`, `dỗi → zỗi`, `quen → wen` | Luật viết tay, lọc và đặt trọng số theo độ khớp trên train (mục 3) |
| `tone`: đổi, bỏ hoặc đặt sai dấu thanh | `lỗi → lõi`, `có → co`, `của → cụa` | Luật |
| `strip`: bỏ hết dấu của âm tiết | `thôi → thoi`, `đi → di` | Task 9 `strip_diacritics` |
| `elongate`: kéo dài ký tự cuối 2–5 lần | `chết → chếttt`, `ơi → ơiii` | Gold rút gọn 77% ký tự kéo dài trong train, nên dạy kéo dài → rút gọn là đúng với nhãn |
| `split`: tách chữ bằng dấu cách hoặc dấu chấm | `xác → x á c`, `tôi → t.o.i` | Plan; dev có ca thật (`x á c`). Trọng số nhỏ. |

**Luật biến dạng `rule`.** Mỗi luật là một hàm `âm tiết chuẩn → danh sách biến thể`, chỉ áp ở đúng vị trí trong âm tiết:

- **Phụ âm đầu:**
  - `x↔s`, `ch↔tr`, `d→z/j`, `gi→z/j/d`, `r→g/z/d`, `v→d/z`;
  - `qu→w`, `ph→f`, `kh→k`, `ngh→ng`, `th→t`, `nh→n`.
- **Âm cuối:**
  - `n↔ng`, `c↔t`, `nh→n`;
  - `i→y` và `y→i` ở vần cuối.
- **Vần:**
  - `ôi→ui`/`ồi→ùi` (`thôi→thui`, `rồi→rùi`), `ơi→ui`, `ê→i`;
  - `uô→u` (`muốn→mún`), `ươ→ư`, `iê→i` (`biết→bít`), `ay→ai`.

Danh sách cuối cùng không cứng: luật nào không khớp đủ số cặp thật trong train thì bị loại tự động (mục 3).

`tone` cũng là một nhóm luật cùng cơ chế:

- `ngã↔hỏi`, `sắc→nặng`;
- bỏ dấu thanh;
- đặt dấu thanh lên nguyên âm sai.

### 3. Đối chiếu luật với train

- Lấy mọi cặp 1-1 trong train mà token gốc khác gold (khoảng 13.8k), đưa về chữ thường và bỏ dấu câu.
- Với mỗi luật, đếm số cặp mà **luật áp lên gold ra đúng token gốc**, ví dụ `rule("rồi")` chứa `"gòi"` thì luật `r→g` khớp.
- Luật khớp dưới `MIN_MATCHES = 3` cặp thì bị loại.
- Trọng số bốc luật ∝ `sqrt(số cặp khớp)`. Căn bậc hai để luật phổ biến không lấn hết luật hiếm, vì kiểu viết hiếm mới là cái model thiếu.
- Script ghi bảng độ khớp ra `results/augment/rule_coverage.md`, có kèm ví dụ. Bảng này được commit để đọc lại và đưa vào bài viết.

Trọng số giữa các **loại** nhiễu là tham số. Mặc định:

| Loại | Trọng số |
|---|---|
| `lexicon` | 0.35 |
| `rule` | 0.30 |
| `tone` | 0.15 |
| `strip` | 0.10 |
| `elongate` | 0.07 |
| `split` | 0.03 |

### 4. Giao diện code

`src/vlnorm/augment.py`:

- `strip_diacritics(text, ratio, rng) -> str`: như plan.
- `build_variant_lexicon(pairs) -> dict[str, Counter[str]]`: như plan.
- `RULES: dict[str, Callable[[str], list[str]]]`: luật tên → hàm, gồm cả nhóm `tone`.
- `rule_coverage(pairs, rules) -> dict[str, dict]`: số cặp khớp và vài ví dụ cho mỗi luật.
- `deform_token(token, kind, ..., rng) -> str | None`: tách và gắn lại dấu câu bao quanh, giữ hoa/thường của chữ đầu.
- `noisify_pair(pair, config, lexicon, rule_weights, rng) -> Pair | None`.
- `NoiseConfig` (dataclass): `p_token`, trọng số các loại, `min_matches`.

`scripts/make_synthetic.py`:

- Cách gọi: `--seed 42 --out data/synthetic/train_gold_s42.jsonl [--kinds lexicon,rule,...] [--p_token 0.15]`.
- Ghi file JSONL và `rule_coverage.md`, in thống kê: số cặp, số token bị đổi theo từng loại, và 10 ví dụ.

`train_lora.py` thêm `--max_steps N`:

- Truyền vào `SFTConfig(max_steps=N)`; Trainer ưu tiên `max_steps` hơn `num_train_epochs`.
- Ghi vào `train_log.json` các trường `max_steps`, `n_extra` và đường dẫn các file `extra_train`.
- Mặc định `None`, nên các lệnh cũ không đổi.

`notebooks/kaggle_augment.ipynb`:

- Clone repo, tải dữ liệu, chạy `make_synthetic`.
- GPU0: `gemma4-e2b_aug_r16_s42` (mọi loại nhiễu) với `--extra_train ... --max_steps 1048`.
- GPU1: `gemma4-e2b_augrule_r16_s42`, chỉ `rule` + `tone` + `elongate` + `split`, bỏ `lexicon` và `strip`. Run này để biết phần luật mới tự nó có tác dụng không. Đây là quyết định của tôi, vì GPU thứ hai sẵn có.
- Chấm dev với batch 1 như E2B s42.
- Ô kiểm tra in:
  - ERR, P, R của hai run;
  - bootstrap ghép cặp với `gemma4-e2b_r16_s42`;
  - `need_familiarity` (lỗi ở token lạ / mơ hồ / quen) và `sua_qua_tay` của cả ba run;
  - số câu `bien_dang` trong `dev_sample_qwen7b_r16_s42.csv` mà run mới sửa đúng.

Tên run giữ đuôi `_s<seed>` để `summary` gộp nhóm đúng.

### 5. Test (`tests/test_augment.py`, chạy nhanh, không cần GPU)

- 4 test trong plan Task 9: `strip_diacritics` (bỏ hết dấu / không bỏ), lexicon chỉ học từ cặp được truyền vào, chạy tất định.
- Luật cho ra đúng ví dụ thật: `x→s` trên "xin" có "sin"; `d→z` trên "dỗi" có "zỗi"; `qu→w` trên "quen" có "wen"; `r→g` trên "rồi" có "gồi"/"gòi" theo bảng vần.
- `noisify_pair` không đổi `normalized`, và không đụng token gold đã sửa.
- `noisify_pair` không đụng số, URL, emoticon, từ tiếng Anh, và giữ nguyên dấu câu dính vào token.
- Cặp tổng hợp chấm được bằng `metrics.score` mà không lỗi, kể cả ca `split` (n-1).
- `rule_coverage` đếm đúng trên vài cặp viết tay.
- `train_lora --max_steps` được đưa vào `SFTConfig`, kiểm bằng `parse_args` và hàm dựng config, không train thật.

## Phần để người viết code tự quyết

- Regex âm tiết tiếng Việt cụ thể; bảng vị trí đặt dấu thanh.
- Bộ ví dụ in ra; cách trình bày `rule_coverage.md`.
- Giá trị chính xác của `MIN_MATCHES` và trọng số các loại. Nếu bảng độ khớp cho thấy mặc định không hợp lý thì sửa trước khi chạy Kaggle và ghi lý do.

## Thử nghiệm và cách đọc kết quả

- **Baseline:** `gemma4-e2b_r16_s42`, dev ERR 0.7860, 1048 bước.
- **Seed của dữ liệu tổng hợp cố định (42) cho mọi seed train.** Khi chạy seed 43/44, file JSONL vẫn y hệt, nên dao động giữa các seed chỉ đến từ quá trình train. Đây là quyết định của tôi. Sinh lại theo từng seed sẽ trộn hai nguồn dao động.
- **So sánh:** cùng seed và cùng số bước. Với 1048 bước × 16 = 16 768 mẫu, mỗi câu (thật hoặc tổng hợp) được thấy khoảng 1 lần, thay vì 2 lần như baseline. Nếu ERR giảm, một nguyên nhân có thể là câu thật được thấy ít lần hơn. Khi đó mới thử thêm bước (2096) để tách hai yếu tố.
- **Nếu ERR tăng có ý nghĩa:** chạy seed 43/44 cho cấu hình đó. Sau đó áp cùng công thức lên Gemma-4-E4B. Test chỉ chạy một lần cho cấu hình cuối.
- Seed s43/s44 của E2B (đang chạy) cho biết dao động giữa các seed, khoảng ±0.004 ở Qwen2.5-7B. Chênh lệch nhỏ hơn mức đó thì coi như không có tác dụng.

## Lần 1: kết quả và bản v2 (2026-12-11)

**Kết quả lần 1** (dev, s42, 1048 bước): `aug` 0.7851, `augrule` 0.7865, baseline 0.7860. Không khác biệt (bootstrap ghép cặp, CI chứa 0). Dữ liệu có tác dụng đúng hướng ở phía recall: recall 0.828 → 0.844/0.847, lỗi ở token lạ 99 → 84/87, câu `bien_dang` gán nhãn tay 38 → 47/44 trên 68 token. Nhưng precision giảm 0.851 → 0.840, sửa quá tay tăng 90 → 125/129. `augrule` (không có từ điển) cũng sửa quá tay như `aug`, nên nguyên nhân không nằm ở từ điển. Đo ra hai nguyên nhân:

1. **Va chạm với từ thật:** 16,6% token nhiễu thêm vào là một cách viết mà train gặp ≥3 lần và sửa dưới 30% (`thì→thi`: "thi" được giữ 91/92 lần; `còn→con`: 516/520). Dữ liệu tổng hợp dạy sửa những từ mà dữ liệu thật giữ nguyên.
2. **Mật độ lỗi:** câu tổng hợp có 30,7% token cần sửa, so với 16,1% ở câu thật, vì nhiễu cộng lên lỗi sẵn có. Khoảng 25 lần sửa quá tay mới rơi vào những từ mà dữ liệu tổng hợp chưa từng biến dạng, nghĩa là model nói chung sửa mạnh tay hơn.

**Bản v2.** Thêm hai tham số vào `NoiseConfig`. Mặc định cả hai đều tắt, nên dữ liệu lần 1 sinh lại vẫn giống từng byte.

- `collision_max_edit_rate` (v2a: 0.3, cùng ngưỡng với bộ lọc từ điển) và `collision_min_seen` (3). `kept_forms(train)` trả tập cách viết như trên. Biến dạng nào ra một cách viết trong tập này thì bị bỏ, và thử loại nhiễu hoặc lượt khác. Riêng `split` có dấu cách thì không kiểm, vì model học gộp lại chứ không học sửa một từ thật. Thống kê ghi số lần chặn ở khóa `blocked`. Va chạm còn 0%.
- `max_noisy_tokens` (v2b: 1): bỏ xác suất `p_token`, làm nhiễu đúng k token mỗi câu. Mật độ lỗi còn 24,5%. Cái giá: số token nhiễu giảm từ khoảng 14 nghìn xuống 8 352, nên phần recall tăng có thể nhỏ hơn.

Hai run `gemma4-e2b_aug2a_r16_s42` và `gemma4-e2b_aug2b_r16_s42` chạy bằng `notebooks/kaggle_augment.ipynb`, so với cả baseline lẫn `aug`. Mục tiêu: recall tăng như lần 1 trong khi sửa quá tay quay về gần 90. Nếu cả hai vẫn không tăng ERR, dừng hướng augmentation và chốt E2B r16 thường.

**Kết quả v2 (seed 42):**

| | ERR | ΔERR so với baseline (CI 95%) | P | R | Sửa quá tay (baseline 90) |
|---|---|---|---|---|---|
| v2a | 0.7954 | +0.009 [−0.006, +0.026] | 0.850 | 0.843 | 101 |
| v2b | 0.7935 | +0.008 | 0.858 | 0.842 | 104 |

Chặn va chạm có tác dụng: số lần sửa quá tay mới rơi vào từ thật giảm từ 25 xuống 12. Giảm mật độ không thêm gì (v2a so với v2b: +0.002, CI chứa 0).

**Bước tiếp:** chạy v2a ở seed 43/44 (`gemma4-e2b_aug2a_r16_s43/s44`, cùng `v2a_s42.jsonl`). Quy tắc quyết định, đặt trước khi có kết quả: chọn v2a nếu trung bình 3 seed lớn hơn trung bình baseline (0.7903) **và** v2a thắng baseline cùng seed ở cả 3 seed. Nếu không, chốt E2B r16 thường.

## Kết luận (2026-12-12): không dùng augmentation

v2a ở 3 seed có ERR 0.7915 ± 0.0035, baseline 0.7903 ± 0.0094 (Δ +0.0012). v2a thắng ở s42 và s43, thua ở s44 (−0.012). Theo quy tắc đặt trước, **không chọn**; cấu hình cuối của E2B là r16 thường.

Tác dụng thật, lặp lại ở cả 3 seed, nhưng bù trừ nhau:

| | Baseline (3 seed) | v2a (3 seed) |
|---|---|---|
| Recall | 0.828–0.842 | 0.843 ở cả 3 seed |
| Lỗi ở token lạ | 92–99 | 82–84 |
| Precision | 0.850–0.864 | 0.842–0.850 |
| Sửa quá tay | 87–98 | 101–116 |

v2a cũng ít dao động giữa các seed hơn. Mức tăng `bien_dang` 38 → 47 ở s42 là do baseline s42 thấp (s43/s44 đạt 46–47/68), không phải nhờ augmentation.
