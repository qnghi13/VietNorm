# Phân tích lỗi tự động (test)

Sinh bằng `python -m vlnorm.error_report --split test`. Token = âm tiết của câu gốc, căn chỉnh như metric.

Gold: 2149 token cần sửa; trong đó 0 token chỉ đổi vị trí dấu thanh (hoà → hòa) và 2 token chỉ đổi hoa/thường.

## Loại lỗi

- bo_sot: cần sửa mà model giữ nguyên · sua_qua_tay: không cần sửa mà model sửa · sua_sai: sửa nhưng sai
- dấu thanh / hoa-thường: số token sai chỉ vì vị trí dấu thanh / chỉ vì hoa-thường (metric vẫn tính là sai)
- ba cột cuối chia các lỗi bo_sot + sua_sai theo token gốc trong train: lạ = chưa gặp; mơ hồ = train chuẩn hóa nhiều cách (cách phổ biến nhất < 70%); quen = train chuẩn hóa nhất quán

| run | ERR | token sai | bo_sot | sua_qua_tay | sua_sai | dấu thanh | hoa-thường | lạ | mơ hồ | quen |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma4-e4b_r16_s42 | 0.8455 | 332 | 129 (39%) | 62 (19%) | 141 (42%) | 1 | 14 | 77 (29%) | 59 (22%) | 134 (50%) |
| gemma4-e2b_r16_s42 | 0.8083 | 412 | 141 (34%) | 70 (17%) | 201 (49%) | 2 | 13 | 108 (32%) | 66 (19%) | 168 (49%) |
| qwen7b_r16_s42 | 0.8139 | 400 | 130 (32%) | 48 (12%) | 222 (56%) | 1 | 11 | 118 (34%) | 69 (20%) | 165 (47%) |
| qwen1.5b_r16_s42 | 0.7431 | 552 | 224 (41%) | 66 (12%) | 262 (47%) | 1 | 9 | 167 (34%) | 78 (16%) | 241 (50%) |
| vit5_s42 | 0.6696 | 710 | 281 (40%) | 157 (22%) | 272 (38%) | 1 | 9 | 184 (33%) | 91 (16%) | 278 (50%) |
| bartpho_s42 | 0.6263 | 803 | 311 (39%) | 205 (26%) | 287 (36%) | 1 | 9 | 193 (32%) | 99 (17%) | 306 (51%) |

## ERR theo % token cần sửa trong câu

Nhóm 0%: câu không cần sửa gì, ERR không xác định → ghi accuracy (thấp hơn 1 = model sửa quá tay).

| run | 0–10% (n=259 câu) | 10–20% (n=458 câu) | 20–30% (n=147 câu) | >30% (n=181 câu) |
|---|---|---|---|---|
| gemma4-e4b_r16_s42 | 0.8152 | 0.8727 | 0.8413 | 0.8320 |
| gemma4-e2b_r16_s42 | 0.8000 | 0.8554 | 0.7957 | 0.7658 |
| qwen7b_r16_s42 | 0.8303 | 0.8594 | 0.8365 | 0.7381 |
| qwen1.5b_r16_s42 | 0.7818 | 0.7984 | 0.7356 | 0.6641 |
| vit5_s42 | 0.6182 | 0.7135 | 0.7380 | 0.6009 |
| bartpho_s42 | 0.5697 | 0.6565 | 0.6995 | 0.5732 |

## So sánh gemma4-e4b_r16_s42 với các run khác (số token sai)

| run khác | cả hai sai | chỉ gemma4-e4b_r16_s42 sai | chỉ run khác sai |
|---|---|---|---|
| gemma4-e2b_r16_s42 | 260 | 72 | 152 |
| qwen7b_r16_s42 | 241 | 91 | 159 |
| qwen1.5b_r16_s42 | 257 | 75 | 295 |
| vit5_s42 | 255 | 77 | 455 |
| bartpho_s42 | 260 | 72 | 543 |

## gemma4-e4b_r16_s42: lỗi bỏ sót (gốc → gold) hay gặp nhất

| lỗi | số lần |
|---|---|
| `chớ → chứ (pred: chớ)` | 3 |
| `dì → gì (pred: dì)` | 2 |
| `cụng → cũng (pred: cụng)` | 2 |
| `nghĩ → nghỉ (pred: nghĩ)` | 2 |
| `ga → ra (pred: ga)` | 2 |
| `chẻ → trẻ (pred: chẻ)` | 2 |
| `tróa → chó (pred: tróa)` | 2 |
| `tui → tôi (pred: tui)` | 2 |
| `ý → ấy (pred: ý)` | 2 |
| `bjk → biết (pred: bjk)` | 2 |
| `chơ → chứ (pred: chơ)` | 2 |
| `jk → đi (pred: jk)` | 2 |
| `ha → hả (pred: ha)` | 1 |
| `hỏng → không (pred: hỏng)` | 1 |
| `2005 → ∅ (pred: 2005)` | 1 |
| `dư → như (pred: dư)` | 1 |
| `nóa → nó (pred: nóa)` | 1 |
| `khoang → khoan (pred: khoang)` | 1 |
| `thực → thật (pred: thực)` | 1 |
| `dỡn → giỡn (pred: dỡn)` | 1 |
| `10d, → 10d, nhưng (pred: 10d,)` | 1 |
| `nhưng → ∅ (pred: nhưng)` | 1 |
| `hành → hàng (pred: hành)` | 1 |
| `bvs → băng vệ sinh (pred: bvs)` | 1 |
| `quằng → hoàng (pred: quằng)` | 1 |

## gemma4-e4b_r16_s42: lỗi sửa sai (gốc → gold, pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `t → tao (pred: tôi)` | 7 |
| `c → cậu (pred: chị)` | 6 |
| `m → mình (pred: mày)` | 4 |
| `ó → á (pred: đó)` | 2 |
| `E → em (pred: Em)` | 2 |
| `nk → nhưng (pred: nữa)` | 2 |
| `day → đấy (pred: vậy)` | 1 |
| `nỏiii → nổi (pred: nữa)` | 1 |
| `sn → sinh năm 2006 (pred: sinh năm)` | 1 |
| `vày → vầy (pred: vậy)` | 1 |
| `koi → coi (pred: ơi)` | 1 |
| `trừnk → chừng (pred: trời)` | 1 |
| `may → mày (pred: mai)` | 1 |
| `đv → động vật (pred: đơn vị)` | 1 |
| `hong → hông (pred: không)` | 1 |
| `doi → đợi (pred: đời)` | 1 |
| `Bh → Bao giờ (pred: Bao)` | 1 |
| `m → mày (pred: mình)` | 1 |
| `hưa → hai (pred: mưa)` | 1 |
| `trờ → trà (pred: trời)` | 1 |
| `téc → tắc (pred: tặc)` | 1 |
| `CA → công an (pred: Công An)` | 1 |
| `Hông → không (pred: Không)` | 1 |
| `cđm → cộng đồng mạng (pred: cái đm)` | 1 |
| `Trùo → Trò (pred: Trời)` | 1 |

## gemma4-e4b_r16_s42: lỗi sửa quá tay (gốc → pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `m → mày` | 2 |
| `pho → phô` | 2 |
| `đẻ → để` | 2 |
| `đc → được` | 2 |
| `nvay → như vậy` | 1 |
| `ổn't → ổn` | 1 |
| `đê → đi` | 1 |
| `ôi, → ơi,` | 1 |
| `a → anh` | 1 |
| `là → ∅` | 1 |
| `gớm → ghét` | 1 |
| `kbiet → không biết` | 1 |
| `đồ → đó` | 1 |
| `RUỘT → ruột` | 1 |
| `mảng → măng` | 1 |
| `cầu → cụt` | 1 |
| `phòng → Phòng` | 1 |
| `nch → nói chuyện thôi` | 1 |
| `đk → ∅` | 1 |
| `lai → lại` | 1 |
| `bô → bố đẹp trai` | 1 |
| `vs → với` | 1 |
| `giám → dám` | 1 |
| `nu9 → nữ chính` | 1 |
| `khs → không hiểu` | 1 |
