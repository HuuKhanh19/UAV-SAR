# FC-NSGA-II cho tìm kiếm cứu nạn đa UAV

Bản **final** cung cấp 24 bộ đầu vào, mã chạy E1 và E2, các tập Pareto tham chiếu và số đo để lập lại bảng của báo cáo. Mỗi cá thể lưu một danh sách ô có thứ tự cho mỗi UAV. Ba thành phần của FC-NSGA-II là Directed Component Crossover (DCC), Front-guided Selection (FGS) và Patch Mutation (PM).

## Cài đặt

Dùng CPython 3.13 từ thư mục chứa kho mã. Trên Windows, kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1`. Trên Linux hoặc macOS dùng `source .venv/bin/activate`.

```sh
git clone --branch final --depth 1 https://github.com/HuuKhanh19/UAV-SAR.git
cd UAV-SAR/fc_nsga2
python -m venv .venv
```

Sau khi kích hoạt môi trường, chạy

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python tables.py
```

Môi trường đo dùng Python 3.13.9, NumPy 2.2.6, SciPy 1.18.0, pandas 3.0.5 và pymoo 0.6.1.5. Lệnh `tables.py` tạo các tệp CSV trong `tables-local` từ số đo đi kèm, không yêu cầu GPU hoặc dữ liệu ảnh gốc. Kiểm tra nhanh ở `means.csv` cho M7 có HV 0,531701 và IGD+ 0,005729.

## Chạy tìm kiếm mới

```sh
python run.py --method A0 --case S7_nominal --seed 2601
python run.py --method E2 --case S7_nominal --seed 2601 --workers 2
python run.py --method all --case all --seed all --workers 8 --output full-run
```

Lệnh đầu chạy 30 giây. Lệnh thứ hai chạy sáu biến thể. Lệnh cuối chạy đủ 2.880 lượt, tương đương 24 giờ tìm kiếm tuần tự. Có thể chọn từng M1–M7, A0–A5, E1 hoặc E2. Để thử nhanh, dùng `--seconds 3 --output quick`. Dùng thư mục khác khi đổi ngân sách. Chạy lại cùng lệnh để tiếp tục sau gián đoạn. Mỗi lần chỉ dùng một tiến trình điều phối cho một thư mục.

Mặc định, `runs-local` lưu từng lần thử theo bản đồ, seed và phương pháp. `summary.json` ghi chỉ số, `archive.npz` lưu tuyến X (chỉ số ô từ 0, đệm −1) và hai mục tiêu F, `events.npz` lưu thời điểm cùng hai mục tiêu của từng nghiệm đã nhận. Các lượt dùng DCC có thêm `dcc.json`. Mọi tuyến đầu ra được kiểm tra độc lập trước khi ghi dấu hoàn thành.

| Mã | Lai ghép | Chọn con | Đột biến |
|---|---|---|---|
| M7 = A0 | DCC | FGS | PM |
| A1 | Patch | FGS | PM |
| A2 | DCC | P-bin | PM |
| A3 | DCC | FGS | Một thao tác tuyến |
| A4 | Sao chép cha | Không áp dụng | PM |
| A5 | Thành phần vô hướng | FGS | PM |

M1–M6 lần lượt là NSGA-II, MOEA/D, NSGA-II Route + LS và các bản thích nghi PX-EA, HALNS, Reactive GRASP. Xem [cấu hình](protocol.json), [khởi tạo và ghép toán tử](solver/report_e1e2.py), [đồ thị phụ thuộc](solver/directed_components.py), [chọn con](solver/cost_variation.py) và [tối ưu patch](solver/decision_variation.py).

## Dữ liệu và cách so sánh

- [SAREnv](https://doi.org/10.3390/drones9090628) cung cấp bản đồ 7, 8, 16, 17, 31, 32, 46 và 47. Bản nguồn [namurproject/SAREnv](https://github.com/namurproject/SAREnv/tree/0f2d344d17c0b9c18cec2176dd9b171beba727d6) có [giấy phép MIT](instances/LICENSE-SAREnv.txt). Mỗi cửa sổ đặt quanh điểm trung tâm, cộng khối 2 × 2 pixel và chuẩn hóa theo khối lượng trong cửa sổ. Đầu vào chứa tọa độ theo mét, xác suất ô, căn cứ, tốc độ, công suất, pin, hạn thời gian và thời gian quan sát.
- [POP](https://doi.org/10.1038/s41597-025-04600-0) cung cấp độ nhạy theo người trên 2.320 ảnh hiệu chuẩn F13–F16. Ba tỷ lệ 4.426, 5.146 và 5.362 trên 6.546 nhãn đã được đưa vào ma trận q. Việc chạy tổ hợp tuyến không cần huấn luyện lại YOLOv8n.
- Mỗi bản đồ có ba cấu hình và mười seed 2601–2610. M7 được dùng chung giữa E1 và E2. Trong số liệu đã công bố, đợt 1 gồm M1–M6, A1, A4, A5. Đợt 2 gồm M7, A2, A3. Thứ tự chạy, CPU và tải hệ thống có thể làm thay đổi số lượt đánh giá trong 30 giây.
- HV dùng điểm (1,1 × 1,1) theo ký hiệu thập phân Việt Nam, tương ứng `[1.1, 1.1]`. Tệp trong `reference` là hợp không trội của 12 phương pháp trên mỗi bộ đầu vào. Lần chạy mới dùng cố định các tập này cho IGD+. Wilcoxon hai phía ghép cặp theo 8 bản đồ, hiệu chỉnh Holm riêng từng thí nghiệm và từng chỉ số.
- `measurements/effort.csv` đối chiếu thêm M7 và A5 tại 9.800 nghiệm đã đánh giá, ở số lượt nhỏ hơn trong từng cặp và ở 30 giây. Chẩn đoán này dùng các tiền tố của lịch sử tìm kiếm. Số liệu của báo cáo nằm trong `measurements`. Các tệp kết quả của người dùng được ghi riêng.
