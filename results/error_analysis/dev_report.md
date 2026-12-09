# Phân tích lỗi tự động (dev)

Sinh bằng `python -m vlnorm.error_report --split dev`. Token = âm tiết của câu gốc, căn chỉnh như metric.

Gold: 2136 token cần sửa; trong đó 1 token chỉ đổi vị trí dấu thanh (hoà → hòa) và 1 token chỉ đổi hoa/thường.

## Loại lỗi

- bo_sot: cần sửa mà model giữ nguyên · sua_qua_tay: không cần sửa mà model sửa · sua_sai: sửa nhưng sai
- dấu thanh / hoa-thường: số token sai chỉ vì vị trí dấu thanh / chỉ vì hoa-thường (metric vẫn tính là sai)
- ba cột cuối chia các lỗi bo_sot + sua_sai theo token gốc trong train: lạ = chưa gặp; mơ hồ = train chuẩn hóa nhiều cách (cách phổ biến nhất < 70%); quen = train chuẩn hóa nhất quán

| run | ERR | token sai | bo_sot | sua_qua_tay | sua_sai | dấu thanh | hoa-thường | lạ | mơ hồ | quen |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen7b_r16_s42 | 0.7757 | 479 | 156 (33%) | 92 (19%) | 231 (48%) | 3 | 13 | 101 (26%) | 54 (14%) | 232 (60%) |
| qwen1.5b_r16_s42 | 0.7219 | 594 | 222 (37%) | 82 (14%) | 290 (49%) | 2 | 7 | 149 (29%) | 72 (14%) | 291 (57%) |
| vit5_s42 | 0.6653 | 715 | 257 (36%) | 167 (23%) | 291 (41%) | 3 | 5 | 160 (29%) | 85 (16%) | 303 (55%) |
| bartpho_s42 | 0.5871 | 882 | 305 (35%) | 261 (30%) | 316 (36%) | 2 | 13 | 173 (28%) | 90 (14%) | 358 (58%) |

## ERR theo % token cần sửa trong câu

Nhóm 0%: câu không cần sửa gì, ERR không xác định → ghi accuracy (thấp hơn 1 = model sửa quá tay).

| run | 0–10% (n=294 câu) | 10–20% (n=417 câu) | 20–30% (n=163 câu) | >30% (n=176 câu) |
|---|---|---|---|---|
| qwen7b_r16_s42 | 0.7746 | 0.7816 | 0.8462 | 0.7131 |
| qwen1.5b_r16_s42 | 0.7409 | 0.7578 | 0.7464 | 0.6493 |
| vit5_s42 | 0.6554 | 0.6835 | 0.7609 | 0.5738 |
| bartpho_s42 | 0.5622 | 0.5840 | 0.6840 | 0.5285 |

## So sánh qwen7b_r16_s42 với các run khác (số token sai)

| run khác | cả hai sai | chỉ qwen7b_r16_s42 sai | chỉ run khác sai |
|---|---|---|---|
| qwen1.5b_r16_s42 | 365 | 114 | 229 |
| vit5_s42 | 358 | 121 | 357 |
| bartpho_s42 | 357 | 122 | 525 |

## qwen7b_r16_s42: lỗi bỏ sót (gốc → gold) hay gặp nhất

| lỗi | số lần |
|---|---|
| `thiệt → thật (pred: thiệt)` | 3 |
| `nhể → nhỉ (pred: nhể)` | 3 |
| `hp → học phí (pred: hp)` | 2 |
| `thiệt, → thật, (pred: thiệt,)` | 2 |
| `pv → phỏng vấn (pred: pv)` | 2 |
| `x → xác (pred: x)` | 2 |
| `á → ∅ (pred: á)` | 2 |
| `c → ∅ (pred: c)` | 2 |
| `đau → đâu (pred: đau)` | 2 |
| `Ui → Ôi (pred: Ui)` | 2 |
| `zè → dè (pred: zè)` | 2 |
| `gẩy → gảy (pred: gẩy)` | 2 |
| `bải → bảy (pred: bải)` | 2 |
| `tê → kia (pred: tê)` | 1 |
| `Dơ → Giơ (pred: Dơ)` | 1 |
| `quà → đời (pred: quà)` | 1 |
| `Rán → Ráng (pred: Rán)` | 1 |
| `con → còn (pred: con)` | 1 |
| `,vk → ,vợ (pred: ,vk)` | 1 |
| `hnao → hôm nào cậu (pred: hnao)` | 1 |
| `dụ → vụ (pred: dụ)` | 1 |
| `Hiiiii → Hi (pred: Hiiiii)` | 1 |
| `15p → 15 phút (pred: 15p)` | 1 |
| `giữ → dữ (pred: giữ)` | 1 |
| `dĩ → đĩ (pred: dĩ)` | 1 |

## qwen7b_r16_s42: lỗi sửa sai (gốc → gold, pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `m → mình (pred: mày)` | 7 |
| `t → tôi (pred: tao)` | 6 |
| `c → cậu (pred: chị)` | 5 |
| `c → chị (pred: cậu)` | 5 |
| `t → tao (pred: tôi)` | 4 |
| `hok → hông (pred: không)` | 3 |
| `iêm → em (pred: yêu)` | 3 |
| `t → tớ (pred: tôi)` | 3 |
| `đc → được (pred: ∅)` | 2 |
| `m → mẹ (pred: mày)` | 2 |
| `hong → hông (pred: không)` | 2 |
| `dựt → giật (pred: dữ)` | 2 |
| `vc → vợ chồng (pred: việc)` | 2 |
| `k → không (pred: ∅)` | 2 |
| `hỏng → hông (pred: không)` | 2 |
| `tht → thiệt (pred: thật)` | 1 |
| `wua → quá (pred: vua)` | 1 |
| `đắc → đất (pred: đắt)` | 1 |
| `ko → không (pred: không được như này)` | 1 |
| `sin → xin (pred: sinh)` | 1 |
| `lõi → lỗi (pred: lý)` | 1 |
| `đơi → qua (pred: đón)` | 1 |
| `thieunang → thiểu năng (pred: thằng)` | 1 |
| `c → ∅ (pred: chị)` | 1 |
| `êmmmm → em (pred: ê)` | 1 |

## qwen7b_r16_s42: lỗi sửa quá tay (gốc → pred) hay gặp nhất

| lỗi | số lần |
|---|---|
| `m → mày` | 4 |
| `m → mình` | 2 |
| `cuto → cút` | 2 |
| `nnay → ∅` | 1 |
| `ce → chị` | 1 |
| `gì → gì vậy` | 1 |
| `HCV → ∅` | 1 |
| `éo → đéo` | 1 |
| `bm → ba mẹ tôi` | 1 |
| `Vvi → Với` | 1 |
| `HCV → Huy Chương Vàng` | 1 |
| `mịa → mẹ con mẹ chồng` | 1 |
| `quài → ∅` | 1 |
| `T → Tôi` | 1 |
| `đc → được` | 1 |
| `Mém → Má` | 1 |
| `qq → quần què` | 1 |
| `xog → xong` | 1 |
| `a → anh` | 1 |
| `đem → 带去簽合同等級` | 1 |
| `đi → ∅` | 1 |
| `kí → ∅` | 1 |
| `hợp → ∅` | 1 |
| `đồngđẳng → ∅` | 1 |
| `cấp → ∅` | 1 |
