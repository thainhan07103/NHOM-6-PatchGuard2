# CHƯƠNG 5: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 5.1. Tổng kết kết quả đạt được

Nghiên cứu này đã tái lập và mở rộng có đối chứng phương pháp phòng thủ PatchGuard trên toàn bộ 10.000 ảnh kiểm thử của bộ dữ liệu CIFAR-10 trong môi trường hiện đại (PyTorch 2.14.1+cu130, Python 3.13.16, GPU NVIDIA Tesla T4). Các kết quả cốt lõi đạt được bao gồm:

- **Tái lập chính xác các phương pháp trọng tâm trên 10.000 ảnh CIFAR-10:** Nhóm thực hiện đã tái lập thành công `Mask-BN` (`BagNet-17`), `Mask-DS` (`DS-4-ResNet-18`), `DS` (`DS-4-ResNet-18`) cùng hai mô hình nền không phòng thủ (`ResNet-50` đạt 97,01% và `BagNet-17` đạt 85,38%). Với `Mask-BN`, độ chính xác sạch (*Clean Acc*) và độ chính xác bền vững chứng minh được (*PRA*) lần lượt đạt 84,50% / 63,81% ở kích thước miếng dán 0,4% và 83,86 ± 0,00% / 47,32 ± 0,00% ở kích thước 2,4% (qua 3 *seed*). Với `Mask-DS`, kết quả đạt 84,71% / 69,15% (patch 0,4%) và 84,59% / 57,71% (patch 2,4%), còn `DS` đạt 83,86% / 68,86% và 83,86% / 56,25%.
- **Kiểm chứng ba tuyên bố chính (C1–C3):** Claim C1 được xác nhận trọn vẹn với sai lệch tuyệt đối không quá 0,05 điểm phần trăm so với bài báo gốc và độ lệch chuẩn 0,00% qua 3 *seed*. Claim C2 được tái lập thành công đối với `DS`, `ResNet-50`, `BagNet-17`, đồng thời làm rõ nguyên nhân chênh lệch +9,59 đến +10,52 điểm phần trăm PRA ở `CBN` (đạt 53,79% ở patch 0,4% và 19,82% ở patch 2,4%): kho Google Drive công khai chỉ phát hành duy nhất *checkpoint* `bagnet17_192_cifar.pth` đã qua *provable adversarial training* thay vì bản huấn luyện thông thường. Dù dùng chung trọng số mạnh hơn, `CBN` vẫn kém xa `Mask-BN`, trực tiếp củng cố ưu thế của cơ chế *detect-and-mask* so với *tanh-clipping*. Claim C3 được xác nhận ở nhánh *provable adversarial training* (83,86% Clean Acc / 47,32% PRA).
- **Phát hiện và vá lỗi Lemma 2 trong mã nguồn gốc:** Trong quá trình chạy thực nghiệm mở rộng E2, nhóm thực hiện phát hiện hai lỗi `NameError` (dòng 318 và 325) cùng điều kiện chia 0/0 trong hàm `provable_masking_large_mask()` tại tệp `utils/defense_utils.py`. Sau khi vá lỗi độc lập, kết quả thực nghiệm tại cửa sổ mặt nạ 8×8 đạt 83,35% Clean Acc và 41,67% PRA, khớp sát bảng phụ lục arXiv của tác giả gốc.
- **Hoàn thành E1–E3, khảo sát vùng cảm nhận (RF Ablation) và demo tương tác:** Tổng cộng 26 lượt thực nghiệm mở rộng có đối chứng đã làm rõ ngưỡng gãy chứng minh tại patch 25,0% diện tích ảnh ở E1 (PRA giảm về 0,00% với `Mask-DS` và 0,18% với `Mask-BN`); mức độ nhạy cảm với mặt nạ bảo thủ ở E2 (PRA giảm từ 47,32% xuống 17,87% và Clean Acc giảm từ 83,86% xuống 76,20% khi tăng mặt nạ từ 6×6 lên 14×14); và nghịch lý hiệu năng ở E3 (`Mask-BN-17` suy luận thời gian thực theo Thuật toán 1 chỉ mất 11,26 ± 0,38 ms/ảnh, nhanh gấp khoảng 9,1 lần `Mask-DS` ở mức 102,10 ± 1,51 ms/ảnh, trái ngược với vòng lặp chứng nhận ngoại tuyến Thuật toán 2 vốn chậm hơn gần 4 lần do phải duyệt lưới hai chiều trên CPU). Song song đó, khảo sát *RF Ablation* trên `BagNet-9/17/33` xác nhận rõ sự đánh đổi giữa Clean Acc sau phòng thủ (75,56% → 83,86% → 88,99%) và PRA (51,66% → 47,32% → 42,75%). Nhóm cũng xây dựng notebook minh họa (`05_demo_patchguard.ipynb`) và giao diện demo tương tác Streamlit trực quan hóa cơ chế phát hiện và che phủ miếng dán PGD 30×30 (2,4%), giữ đúng nhãn dự đoán trên 3/3 ảnh CIFAR-10 đạt chứng nhận `Case 2`.

## 5.2. Hạn chế của nghiên cứu

Bên cạnh các kết quả đạt được, nghiên cứu vẫn tồn tại ba hạn chế chính:

- **Phạm vi dữ liệu giới hạn ở CIFAR-10:** Toàn bộ quá trình tái lập và mở rộng mới chỉ được thực hiện trên tập ảnh độ phân giải thấp 32×32 (10 lớp), chưa phản ánh đầy đủ hành vi của mô hình trên các tác vụ thị giác máy tính phức tạp có kích thước ảnh lớn hơn.
- **Chưa tự huấn luyện phiên bản *conventional* cho `BagNet-17`:** Do kho lưu trữ công khai của tác giả gốc không cung cấp *checkpoint* huấn luyện thông thường trên CIFAR-10 và bị giới hạn về thời gian tính toán, nhóm thực hiện chưa tự huấn luyện lại phiên bản này để tái lập trọn vẹn bảng kết quả gốc của `CBN` cũng như vế *conventional* trong Claim C3 (Bảng 14 gốc). Ngoài ra, phương pháp đối chứng `IBP` không kèm trong mã nguồn PatchGuard nên nằm ngoài phạm vi tái lập.
- **Chưa mở rộng sang ImageNette hoặc ImageNet:** Nghiên cứu chưa tiến hành thực nghiệm trên các bộ dữ liệu độ phân giải cao như ImageNette hay ImageNet, do đó chưa trực tiếp kiểm chứng lại sự khác biệt về chi phí tính toán và độ nhạy mặt nạ bảo thủ giữa ảnh nhỏ và ảnh lớn.

## 5.3. Hướng phát triển tiếp theo

Trên cơ sở các kết quả và hạn chế nêu trên, nghiên cứu đề xuất ba hướng phát triển tiếp theo:

- **Hoàn thiện tái lập Claim C3 và `CBN`:** Tự huấn luyện lại *checkpoint* `BagNet-17` theo quy trình *conventional training* trên CIFAR-10 nhằm đối chiếu trọn vẹn cả hai vế của Claim C3 và đánh giá lại đúng điều kiện gốc của `CBN`.
- **Mở rộng quy mô dữ liệu và thế hệ phòng thủ kế nhiệm:** Triển khai đánh giá trên ImageNette và ImageNet để kiểm chứng tính khái quát hóa của các phát hiện từ E1–E3; mở rộng mô hình đe dọa sang bài toán đa miếng dán (*multiple patches*); đồng thời so sánh PatchGuard với các thế hệ phòng thủ kế nhiệm như PatchGuard++ (bổ sung cơ chế phát hiện cảnh báo tấn công) và PatchCleanser.
- **Tối ưu hóa kỹ thuật và đóng góp mã nguồn mở:** Song song hóa vòng lặp chứng nhận Thuật toán 2 của `Mask-BN` trên GPU để rút ngắn thời gian đánh giá trên tập dữ liệu lớn. Đối với kho mã `inspire-group/PatchGuard`, cần đề xuất bổ sung *checkpoint* huấn luyện thông thường, vá các lỗi trong `provable_masking_large_mask()` tại `utils/defense_utils.py`, cập nhật xử lý `sys.path` trong thư mục `misc/` và bảo đảm tương thích tham số `weights_only` trên PyTorch 2.x.

# TÀI LIỆU THAM KHẢO

Brendel, W., & Bethge, M. (2019). Approximating CNNs with bag-of-local-features models works surprisingly well on ImageNet. *Proceedings of the 7th International Conference on Learning Representations (ICLR 2019)*.

Brown, T. B., Mané, D., Roy, A., Abadi, M., & Gilmer, J. (2017). Adversarial patch. *arXiv preprint arXiv:1712.09665*.

Chiang, P.-Y., Ni, R., Abdelkader, A., Zhu, C., Studor, C., & Goldstein, T. (2020). Certified defenses for adversarial patches. *Proceedings of the 8th International Conference on Learning Representations (ICLR 2020)*.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE.

Karmon, D., Zoran, D., & Goldberg, Y. (2018). LaVAN: Localized and visible adversarial noise. *Proceedings of the 35th International Conference on Machine Learning (ICML 2018)* (pp. 2507–2515). PMLR.

Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images* [Technical report]. University of Toronto. https://www.cs.toronto.edu/~kriz/cifar.html

Levine, A., & Feizi, S. (2020). (De)Randomized smoothing for certifiable defense against patch attacks. *Advances in Neural Information Processing Systems (NeurIPS 2020)*, *33*, 6465–6475.

Xiang, C., Bhagoji, A. N., Sehwag, V., & Mittal, P. (2020a). *PatchGuard: Official implementation repository* [Computer software]. GitHub. https://github.com/inspire-group/PatchGuard

Xiang, C., Bhagoji, A. N., Sehwag, V., & Mittal, P. (2020b). PatchGuard: Provable defense against adversarial patches using masks on small receptive fields. *arXiv preprint arXiv:2005.10884*.

Xiang, C., Bhagoji, A. N., Sehwag, V., & Mittal, P. (2021). PatchGuard: A provably robust defense against adversarial patches via small receptive fields and masking. *Proceedings of the 30th USENIX Security Symposium (USENIX Security 21)* (pp. 2237–2254). USENIX Association.

Zhang, Z., Yuan, B., McCoyd, M., & Wagner, D. (2020). Clipped BagNet: Defending against sticker attacks with clipped bag-of-features. *2020 IEEE Security and Privacy Workshops (SPW)* (pp. 55–61). IEEE.
