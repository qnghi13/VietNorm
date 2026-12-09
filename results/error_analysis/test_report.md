# Phân tích lỗi tự động (test)

Sinh bằng `python -m vlnorm.error_report --split test`. Token = âm tiết của câu gốc, căn chỉnh như metric.

Gold: 2149 token cần sửa; trong đó 0 token chỉ đổi vị trí dấu thanh (hoà → hòa) và 2 token chỉ đổi hoa/thường.

## Loại lỗi

- bo_sot: cần sửa mà model giữ nguyên · sua_qua_tay: không cần sửa mà model sửa · sua_sai: sửa nhưng sai
- dấu thanh / hoa-thường: số token sai chỉ vì vị trí dấu thanh / chỉ vì hoa-thường (metric vẫn tính là sai)
- ba cột cuối chia các lỗi bo_sot + sua_sai theo token gốc trong train: lạ = chưa gặp; mơ hồ = train chuẩn hóa nhiều cách (cách phổ biến nhất < 70%); quen = train chuẩn hóa nhất quán

| run | ERR | token sai | bo_sot | sua_qua_tay | sua_sai | dấu thanh | hoa-thường | lạ | mơ hồ | quen |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b_r16_s42 | 0.8139 | 400 | 130 (32%) | 48 (12%) | 222 (56%) | 1 | 11 | 118 (34%) | 69 (20%) | 165 (47%) |
| qwen1.5b_r16_s42 | 0.7431 | 552 | 224 (41%) | 66 (12%) | 262 (47%) | 1 | 9 | 167 (34%) | 78 (16%) | 241 (50%) |
| vit5_s42 | 0.6696 | 710 | 281 (40%) | 157 (22%) | 272 (38%) | 1 | 9 | 184 (33%) | 91 (16%) | 278 (50%) |
| bartpho_s42 | 0.6263 | 803 | 311 (39%) | 205 (26%) | 287 (36%) | 1 | 9 | 193 (32%) | 99 (17%) | 306 (51%) |

## ERR theo % token cần sửa trong câu

Nhóm 0%: câu không cần sửa gì, ERR không xác định → ghi accuracy (thấp hơn 1 = model sửa quá tay).

| run | 0–10% (n=259 câu) | 10–20% (n=458 câu) | 20–30% (n=147 câu) | >30% (n=181 câu) |
|---|---|---|---|---|
| qwen7b_r16_s42 | 0.8303 | 0.8594 | 0.8365 | 0.7381 |
| qwen1.5b_r16_s42 | 0.7818 | 0.7984 | 0.7356 | 0.6641 |
| vit5_s42 | 0.6182 | 0.7135 | 0.7380 | 0.6009 |
| bartpho_s42 | 0.5697 | 0.6565 | 0.6995 | 0.5732 |

## So sánh qwen7b_r16_s42 với các run khác (số token sai)

| run khác | cả hai sai | chỉ qwen7b_r16_s42 sai | chỉ run khác sai |
|---|---|---|---|
| qwen1.5b_r16_s42 | 319 | 81 | 233 |
| vit5_s42 | 316 | 84 | 394 |
| bartpho_s42 | 317 | 83 | 486 |

## qwen7b_r16_s42: lỗi bỏ sót (gốc → gold) hay gặp nhất

| lỗi | số lần |
|---|---|
| `may → mày (pred: may)` | 2 |
| `nghĩ → nghỉ (pred: nghĩ)` | 2 |
| `tui → tôi (pred: tui)` | 2 |
| `ý → ấy (pred: ý)` | 2 |
| `jk → đi (pred: jk)` | 2 |
| `trăng → trắng (pred: trăng)` | 1 |
| `ha → hả (pred: ha)` | 1 |
| `sn → sinh năm 2006 (pred: sn)` | 1 |
| `2005 → ∅ (pred: 2005)` | 1 |
| `dư → như (pred: dư)` | 1 |
| `ks → khách sạn (pred: ks)` | 1 |
| `thực → thật (pred: thực)` | 1 |
| `quan → quang (pred: quan)` | 1 |
| `cả:m → cảm (pred: cả:m)` | 1 |
| `10d, → 10d, nhưng (pred: 10d,)` | 1 |
| `nhưng → ∅ (pred: nhưng)` | 1 |
| `tầu → tàu (pred: tầu)` | 1 |
| `lá,o → láo (pred: lá,o)` | 1 |
| `hành → hàng (pred: hành)` | 1 |
| `bvs → băng vệ sinh (pred: bvs)` | 1 |
| `xiu → xíu (pred: xiu)` | 1 |
| `da → đã (pred: da)` | 1 |
| `bầy → bày (pred: bầy)` | 1 |
| `hưa → hai (pred: hưa)` | 1 |
| `nề → nè (pred: nề)` | 1 |

## qwen7b_r16_s42: lỗi sửa sai (gốc → gold, pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `t → tao (pred: tôi)` | 9 |
| `c → cậu (pred: chị)` | 5 |
| `m → mình (pred: mày)` | 4 |
| `lày → này (pred: vậy)` | 2 |
| `E → em (pred: Em)` | 2 |
| `kai → cái (pred: tay)` | 2 |
| `vt → viết (pred: viết tay)` | 2 |
| `nk → nhưng (pred: nữa)` | 2 |
| `chơ → chứ (pred: chớ)` | 2 |
| `bùn → buồn (pred: bữa)` | 2 |
| `nhâ → nha (pred: nhé)` | 2 |
| `m4~j → mãi (pred: mày)` | 2 |
| `sjnk → sinh (pred: sinh giỏi hỏi)` | 1 |
| `dỏi → giỏi (pred: ∅)` | 1 |
| `truq → trung (pred: truông)` | 1 |
| `bìk → bình (pred: biết)` | 1 |
| `tieu → tiểu (pred: tiêu)` | 1 |
| `vuong → vương (pred: vuông)` | 1 |
| `quoc → quốc (pred: quóc)` | 1 |
| `day → đấy (pred: dạy)` | 1 |
| `ó → á (pred: đó)` | 1 |
| `vày → vầy (pred: vậy)` | 1 |
| `ch → chưa (pred: trời)` | 1 |
| `khoang → khoan (pred: khoảng)` | 1 |
| `teo → tao (pred: tôi)` | 1 |

## qwen7b_r16_s42: lỗi sửa quá tay (gốc → pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `m → mày` | 2 |
| `đc → được` | 2 |
| `có → có tóc bạc` | 1 |
| `ui → ôi` | 1 |
| `nvay → như vậy` | 1 |
| `đê → đi` | 1 |
| `bứt → suất` | 1 |
| `ôi, → ơi,` | 1 |
| `a → anh` | 1 |
| `dòm → dòm ra` | 1 |
| `kbiet → không biết` | 1 |
| `nch → nói chuyện` | 1 |
| `xều → xèo` | 1 |
| `bhx → bảo hiểm` | 1 |
| `chị → chị em` | 1 |
| `xẻo → sầu` | 1 |
| `đk → ∅` | 1 |
| `khổ → ∅` | 1 |
| `vs → với` | 1 |
| `cô → ∅` | 1 |
| `dì → ∅` | 1 |
| `chú → ∅` | 1 |
| `bác → ∅` | 1 |
| `bã → bả` | 1 |
| `giám → dám` | 1 |
