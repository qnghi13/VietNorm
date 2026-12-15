# Phân tích lỗi tự động (dev)

Sinh bằng `python -m vlnorm.error_report --split dev`. Token = âm tiết của câu gốc, căn chỉnh như metric.

Gold: 2136 token cần sửa; trong đó 1 token chỉ đổi vị trí dấu thanh (hoà → hòa) và 1 token chỉ đổi hoa/thường.

## Loại lỗi

- bo_sot: cần sửa mà model giữ nguyên · sua_qua_tay: không cần sửa mà model sửa · sua_sai: sửa nhưng sai
- dấu thanh / hoa-thường: số token sai chỉ vì vị trí dấu thanh / chỉ vì hoa-thường (metric vẫn tính là sai)
- ba cột cuối chia các lỗi bo_sot + sua_sai theo token gốc trong train: lạ = chưa gặp; mơ hồ = train chuẩn hóa nhiều cách (cách phổ biến nhất < 70%); quen = train chuẩn hóa nhất quán

| run | ERR | token sai | bo_sot | sua_qua_tay | sua_sai | dấu thanh | hoa-thường | lạ | mơ hồ | quen |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma4-e4b_r16_s42 | 0.8090 | 408 | 131 (32%) | 82 (20%) | 195 (48%) | 3 | 7 | 77 (24%) | 58 (18%) | 191 (59%) |
| gemma4-e2b_r16_s42 | 0.7860 | 457 | 146 (32%) | 90 (20%) | 221 (48%) | 3 | 9 | 99 (27%) | 52 (14%) | 216 (59%) |
| qwen7b_r16_s42 | 0.7757 | 479 | 156 (33%) | 92 (19%) | 231 (48%) | 3 | 13 | 101 (26%) | 54 (14%) | 232 (60%) |
| qwen1.5b_r16_s42 | 0.7219 | 594 | 222 (37%) | 82 (14%) | 290 (49%) | 2 | 7 | 149 (29%) | 72 (14%) | 291 (57%) |
| vit5_s42 | 0.6653 | 715 | 257 (36%) | 167 (23%) | 291 (41%) | 3 | 5 | 160 (29%) | 85 (16%) | 303 (55%) |
| bartpho_s42 | 0.5871 | 882 | 305 (35%) | 261 (30%) | 316 (36%) | 2 | 13 | 173 (28%) | 90 (14%) | 358 (58%) |

## ERR theo % token cần sửa trong câu

Nhóm 0%: câu không cần sửa gì, ERR không xác định → ghi accuracy (thấp hơn 1 = model sửa quá tay).

| run | 0–10% (n=294 câu) | 10–20% (n=417 câu) | 20–30% (n=163 câu) | >30% (n=176 câu) |
|---|---|---|---|---|
| gemma4-e4b_r16_s42 | 0.7953 | 0.8113 | 0.8586 | 0.7752 |
| gemma4-e2b_r16_s42 | 0.7772 | 0.8113 | 0.8316 | 0.7265 |
| qwen7b_r16_s42 | 0.7746 | 0.7816 | 0.8462 | 0.7131 |
| qwen1.5b_r16_s42 | 0.7409 | 0.7578 | 0.7464 | 0.6493 |
| vit5_s42 | 0.6554 | 0.6835 | 0.7609 | 0.5738 |
| bartpho_s42 | 0.5622 | 0.5840 | 0.6840 | 0.5285 |

## So sánh gemma4-e4b_r16_s42 với các run khác (số token sai)

| run khác | cả hai sai | chỉ gemma4-e4b_r16_s42 sai | chỉ run khác sai |
|---|---|---|---|
| gemma4-e2b_r16_s42 | 313 | 95 | 144 |
| qwen7b_r16_s42 | 313 | 95 | 166 |
| qwen1.5b_r16_s42 | 313 | 95 | 281 |
| vit5_s42 | 317 | 91 | 398 |
| bartpho_s42 | 311 | 97 | 571 |

## gemma4-e4b_r16_s42: lỗi bỏ sót (gốc → gold) hay gặp nhất

| lỗi | số lần |
|---|---|
| `thiệt → thật (pred: thiệt)` | 3 |
| `iêm → em (pred: iêm)` | 3 |
| `nhoa → nha (pred: nhoa)` | 2 |
| `hp → học phí (pred: hp)` | 2 |
| `thiệt, → thật, (pred: thiệt,)` | 2 |
| `á → ∅ (pred: á)` | 2 |
| `đau → đâu (pred: đau)` | 2 |
| `Ui → Ôi (pred: Ui)` | 2 |
| `gẩy → gảy (pred: gẩy)` | 2 |
| `bải → bảy (pred: bải)` | 2 |
| `tê → kia (pred: tê)` | 1 |
| `xn → xét nghiệm (pred: xn)` | 1 |
| `Dơ → Giơ (pred: Dơ)` | 1 |
| `quà → đời (pred: quà)` | 1 |
| `Rán → Ráng (pred: Rán)` | 1 |
| `con → còn (pred: con)` | 1 |
| `hnao → hôm nào cậu (pred: hnao)` | 1 |
| `Hiiiii → Hi (pred: Hiiiii)` | 1 |
| `15p → 15 phút (pred: 15p)` | 1 |
| `giữ → dữ (pred: giữ)` | 1 |
| `tek → thế (pred: tek)` | 1 |
| `dĩ → đĩ (pred: dĩ)` | 1 |
| `c1 → cấp 1 (pred: c1)` | 1 |
| `trưa? → chưa? (pred: trưa?)` | 1 |
| `ý → ấy (pred: ý)` | 1 |

## gemma4-e4b_r16_s42: lỗi sửa sai (gốc → gold, pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `c → chị (pred: cậu)` | 5 |
| `m → mình (pred: mày)` | 4 |
| `c → cậu (pred: chị)` | 3 |
| `c → ∅ (pred: chị)` | 3 |
| `hok → hông (pred: không)` | 3 |
| `t → tao (pred: tôi)` | 3 |
| `t → tớ (pred: tôi)` | 3 |
| `hong → hông (pred: không)` | 2 |
| `vc → vợ chồng (pred: việc)` | 2 |
| `x → xác (pred: vậy)` | 2 |
| `hỏng → hông (pred: không)` | 2 |
| `zè → dè (pred: vậy)` | 2 |
| `ó → đó (pred: á)` | 2 |
| `t → tôi (pred: tao)` | 2 |
| `nhak → nha (pred: nhạc)` | 2 |
| `tht → thiệt (pred: thật)` | 1 |
| `đắc → đất (pred: đắt)` | 1 |
| `đơi → qua (pred: đợi)` | 1 |
| `Đêy → Đây (pred: Đấy)` | 1 |
| `bn → bạn (pred: bao nhiêu)` | 1 |
| `thieunang → thiểu năng (pred: thiếu nắng)` | 1 |
| `ew → yêu (pred: em)` | 1 |
| `bt → biết (pred: bình thường tôi)` | 1 |
| `tx → tài xế nói chuyện (pred: tài)` | 1 |
| `nc → ∅ (pred: xế)` | 1 |

## gemma4-e4b_r16_s42: lỗi sửa quá tay (gốc → pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `m → mày` | 6 |
| `diếm → giếm` | 1 |
| `bảo → nói` | 1 |
| `HCV → ∅` | 1 |
| `éo → đéo` | 1 |
| `bm → ba mẹ tôi` | 1 |
| `Vvi → Viêm xoang` | 1 |
| `êm → ∅` | 1 |
| `HCV → Huy Chương Vàng` | 1 |
| `cầu, → cụt,` | 1 |
| `lẹo → liều` | 1 |
| `cf → ∅` | 1 |
| `mịa → mẹ` | 1 |
| `T → Tôi` | 1 |
| `đc → được` | 1 |
| `chung → ∅` | 1 |
| `qq → quần què` | 1 |
| `xog → xong` | 1 |
| `khoevus → khoe vui` | 1 |
| `chẹc → chết` | 1 |
| `lượt → lược` | 1 |
| `a → anh` | 1 |
| `广 → quảng` | 1 |
| `tr → triệu` | 1 |
| `bảy → 7tr` | 1 |
