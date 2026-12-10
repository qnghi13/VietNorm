# Luật biến dạng: độ khớp với các cặp sửa thật trong train

Một luật **khớp** một cặp sửa 1-1 của train khi áp luật lên từ gold ra đúng token gốc (`r→g`: `rồi` → `gồi`). Luật khớp dưới 3 cặp bị loại; luật được dùng có trọng số ∝ √(số cặp khớp). Từ điển biến thể (loại `lexicon`) có 841 từ chuẩn.

| Luật | Cặp khớp | Dùng | Tỉ lệ bốc | Ví dụ (gốc→gold) |
|---|---:|---|---:|---|
| `thanh:bỏ` | 203 | có | 5.2% | quy→quỷ, thây→thấy, mơi→mới, ne→nè, tôn→tốn |
| `đầu:v→z` | 192 | có | 5.0% | zậy→vậy, zới→với, zô→vô, zà→và, zui→vui |
| `vần:uô→u` | 192 | có | 5.0% | mún→muốn, lun→luôn, đúi→đuối, đủi→đuổi, bùn→buồn |
| `vần:iê→i` | 186 | có | 4.9% | nhìu→nhiều, phiu→phiêu, bít→biết, nhin→nhiên, lim→liêm |
| `vần:yê→i` | 163 | có | 4.6% | iu→yêu, íu→yếu |
| `mũ:ô→o` | 163 | có | 4.6% | mõi→mỗi, ròi→rồi, hong→hông, khong→không, nọi→nội |
| `vần:ôi→ui` | 133 | có | 4.2% | hùi→hồi, lũi→lỗi, rùi→rồi, thui→thôi, nủi→nổi |
| `đầu:v→d` | 118 | có | 3.9% | dậy→vậy, dui→vui, dô→vô, dẻ→vẻ, dọng→vọng |
| `vần:ươ→ư` | 70 | có | 3.0% | cừi→cười, ngừi→người, dứi→dưới, lựng→lượng, đực→được |
| `cuối:n→ng` | 59 | có | 2.8% | luông→luôn, hèng→hèn, lêng→lên, tiềng→tiền, bạng→bạn |
| `đầu:tr→ch` | 57 | có | 2.7% | chời→trời, chóc→tróc, châu→trâu, chăm→trăm, chầm→trầm |
| `đầu:gi→d` | 55 | có | 2.7% | dùm→giùm, dà→già, dơ→giơ, dành→giành, dả→giả |
| `cuối:t→c` | 53 | có | 2.6% | thiệc→thiệt, thậc→thật, nước→nướt, ghéc→ghét, mệc→mệt |
| `đầu:kh→h` | 47 | có | 2.5% | hông→không, hóc→khóc |
| `thanh:hỏi→ngã` | 47 | có | 2.5% | rũ→rủ, xĩu→xỉu, dỡ→dở, lữa→lửa, nỗi→nổi |
| `đầu:n→l` | 45 | có | 2.4% | lực→nực, lỗi→nỗi, lên→nên, lày→này, liềm→niềm |
| `thanh:ngã→hỏi` | 42 | có | 2.3% | củng→cũng, sẳn→sẵn, nửa→nữa, dẩn→dẫn, chổ→chỗ |
| `vần:ây→i` | 40 | có | 2.3% | mí→mấy, thí→thấy, í→ấy, vị→vậy, mí→mâý |
| `mũ:ơ→o` | 40 | có | 2.3% | oi→ơi, oii→ơii, lóp→lớp, cừoi→cười, dứoi→dưới |
| `đầu:r→g` | 34 | có | 2.1% | guột→ruột, gồi→rồi, ga→ra, gất→rất, gớt→rớt |
| `cuối:ng→n` | 29 | có | 1.9% | cũn→cũng, đừn→đừng, đún→đúng, chún→chúng, nhưn→nhưng |
| `vần:ay→ai` | 27 | có | 1.9% | mài→mày, dại→dạy, nài→này, mai→may, chải→chảy |
| `vần:ê→i` | 27 | có | 1.9% | kiu→kêu, chít→chết, liu→lêu, níu→nếu, mịt→mệt |
| `đầu:l→n` | 24 | có | 1.8% | nà→là, nại→lại, nạnh→lạnh, nùng→lùng, nung→lung |
| `đầu:ch→tr` | 21 | có | 1.7% | trứ→chứ, trúa→chúa, trết→chết, truồng→chuồng, trải→chải |
| `đầu:gi→z` | 21 | có | 1.7% | záo→giáo, zang→giang, zàu→giàu, zì→gì, zá→giá |
| `đầu:x→s` | 20 | có | 1.6% | sin→xin, sài→xài, sở→xở, sấu→xấu, sịn→xịn |
| `đầu:s→x` | 18 | có | 1.5% | xỉ→sỉ, xương→sương, xạc→sạc, xắc→sắc, xợ→sợ |
| `mũ:â→a` | 18 | có | 1.5% | tam→tâm, đay→đây, đau→đâu, gay→gây, nhan→nhân |
| `mũ:ê→e` | 16 | có | 1.4% | thé→thế, ghe→ghê, viẹc→việc, ché→chế, hét→hết |
| `cuối:nh→n` | 15 | có | 1.4% | mìn→mình, chín→chính, bìn→bình, tĩn→tĩnh, an→anh |
| `mũ:ă→a` | 14 | có | 1.4% | đảng→đẳng, an→ăn, mang→măng, thát→thắt, gang→găng |
| `đầu:d→z` | 13 | có | 1.3% | zục→dục, zụng→dụng, zữ→dữ, zuyên→duyên, zạ→dạ |
| `mũ:đ→d` | 13 | có | 1.3% | dời→đời, di→đi, dĩa→đĩa, dúng→đúng, diếc→điếc |
| `cuối:c→t` | 12 | có | 1.3% | nhứt→nhức, khát→khác, đượt→được, đặt→đặc, mắt→mắc |
| `cuối:i→y` | 11 | có | 1.2% | tôy→tôi, thơy→thơi, rồy→rồi, lỗy→lỗi |
| `vần:ơi→ui` | 11 | có | 1.2% | trùi→trời, ui→ơi |
| `mũ:ư→u` | 11 | có | 1.2% | tuởng→tưởng, tuợng→tượng, chua→chưa, nguời→người, nủa→nửa |
| `đầu:ngh→ng` | 6 | có | 0.9% | ngệ→nghệ, ngĩ→nghĩ, nge→nghe |
| `đầu:r→z` | 5 | có | 0.8% | zăng→răng, zơi→rơi, zén→rén, ziêng→riêng, za→ra |
| `đầu:r→d` | 5 | có | 0.8% | da→ra, dồi→rồi, dồ→rồ, dất→rất |
| `đầu:qu→w` | 4 | có | 0.7% | wá→quá, wa→qua, wê→quê, wan→quan |
| `đầu:ph→f` | 4 | có | 0.7% | fò→phò, fim→phim, fải→phải |
| `thanh:sắc→nặng` | 3 | có | 0.6% | quạ→quá, lẹt→lét, tịch→tích |
| `thanh:nặng→sắc` | 3 | có | 0.6% | kíp→kịp, bất→bật, tất→tật |
| `cuối:ch→t` | 2 | loại |  | chít→chích, lịt→lịch |
| `đầu:nh→n` | 1 | loại |  | nịn→nhịn |
| `đầu:d→j` | 0 | loại |  |  |
| `đầu:gi→j` | 0 | loại |  |  |
| `đầu:kh→k` | 0 | loại |  |  |
| `đầu:th→t` | 0 | loại |  |  |
