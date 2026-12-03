# Báo cáo cá nhân — Lab 19

## 1. Thông tin

- Họ và tên — Vũ Nguyễn Hoàng MInh
- MSSV — 2A202603541
- Lớp — K5 · L3/L4 · Track 2, theo thông tin trong đề
- Repo — [GitHub](https://github.com/LufkyMama/K5-L3L4-Track2-DAY19-VuNguyenHoangMinh-2A202603541-Lakehouse-AI-Data)
- Commit chứa code và kết quả — [862bc9c](https://github.com/LufkyMama/K5-L3L4-Track2-DAY19-VuNguyenHoangMinh-2A202603541-Lakehouse-AI-Data/commit/862bc9c84e522a5339f5543a8a5eb79d236ccd61)
- Môi trường đã chạy — Windows 11, Python 3.12.10, NumPy 2.0.2 và pytest 8.4.2

## 2. Tóm tắt cách làm

Nạp corpus LogiX-VN v1 và ghi snapshot vào run manifest trước khi cập nhật v2. Đọc lại snapshot v1 qua manifest để truy lại dữ liệu đầu vào của lượt chạy cũ. Với tài liệu thu hồi, ghi chunk vào file riêng để đo thời điểm dòng biến mất khi đọc và thời điểm file biến mất trên đĩa. Với embedding, lưu các hàng vector theo khóa gồm hash nội dung, model và số chiều để có thể tái sử dụng vector và giữ nhiều phiên bản cùng lúc.

Các checkpoint M1–M5 và stretch S1 đã được chạy. Engine dùng JSON/JSONL để mô phỏng snapshot, manifest và thao tác trên bảng. Embedder xác định vector bằng hash. `Qwen3-Embedding-0.6B-LocalZeroKey` là ID cấu hình của bài và lượt chạy sử dụng bộ mô phỏng, không tải hay gọi Qwen.

## 3. Kết quả và bằng chứng
```powershell
python lab/tools/check_frozen.py
python lab/src/template.py
python lab/tools/test_lab.py lab/tests/autograder -q -m "not stretch"
python lab/tools/test_lab.py lab/tests/test_edge_cases.py lab/tests/test_frozen.py -q
python lab/tools/test_lab.py lab/tests/autograder -q -m stretch
python lab/tools/test_lab.py lab/tests -q
```

| Checkpoint | Kết quả quan sát | Bằng chứng |
| --- | --- | --- |
| M1 — Time Travel | Snapshot ghim `1001` đọc được chính sách COD `1.5%`. Latest đọc được `2.0%` và con trỏ hiện tại vẫn ở v2 sau khi đọc lịch sử. | [Log core](../../lab/results/pytest-core.txt), [manifest](../../lab/results/run_manifest.json) |
| M2 — Direct Path và Catalog | Đọc trực tiếp qua metadata được 8 dòng. Lệnh ghi bị chặn bằng `PermissionError`. Ghi qua catalog tạo dòng thứ 9 và snapshot mới. | [Log core](../../lab/results/pytest-core.txt) |
| M3 — Xóa và thu hồi file | Sau logical delete, chunk biến mất ở latest nhưng còn đọc được ở snapshot cũ và file vẫn tồn tại. Sau expire, catalog không đọc được snapshot cũ nhưng file còn trên đĩa. Sau orphan cleanup, file thu hồi biến mất. | [Log core](../../lab/results/pytest-core.txt) |
| M4 — Re-embed theo hash | Số lần gọi embedder lần lượt là 8 cho v1 ở 64d, 2 khi cập nhật v2 ở 64d và 8 khi chuyển v2 sang 128d. Tổng 18 hàng, giữ cả hai số chiều. | [Log core](../../lab/results/pytest-core.txt) |
| M5 — Partition Pruning | Plan có 4 file, bỏ qua 3 và đọc 1. Truy vấn HN-CG trả về `CHUNK-COD-01A` và `CHUNK-COD-01B`. | [Log core](../../lab/results/pytest-core.txt) |
| S1 — Stretch v2→v3 | Snapshot v2 đọc được 8 dòng. Snapshot sau xóa ở v3 đọc được 7 dòng có `_row_id`. Engine ghi một sidecar JSON mô phỏng deletion vector. | [Log stretch](../../lab/results/pytest-stretch.txt) |

Log core có **8 test đạt**, [log kiểm tra biên và FROZEN](../../lab/results/pytest-edge.txt) có **20 test đạt**, và log stretch có **2 test đạt**. Lệnh chạy toàn bộ `lab/tests` trả về **35 test đạt**. Kiểm tra FROZEN xác nhận **17/17 file** khớp bản phát hành.

## 4. Quyết định kỹ thuật

Khóa tra cứu vector gồm `(chunk_hash, model_id, dimension)`. Hash xác định nội dung đã được nhúng. Model và số chiều xác định cấu hình vector. Khi hai chunk đổi nội dung ở v2, chỉ hai khóa 64d mới cần tính. Khi chuyển sang 128d, cả tám chunk cần vector mới dù hash nội dung giữ nguyên. Giữ các hàng 64d tốn thêm dung lượng nhưng cho phép tiếp tục đọc cấu hình cũ trong lúc chuyển sang cấu hình mới.

Kết quả đo trong lab là số lần gọi bộ mô phỏng. Hiệu năng và chất lượng truy hồi của mô hình embedding thật cần phép đo riêng. Tương tự, sidecar ở S1 là JSON của engine mô phỏng và không dùng để kiểm tra khả năng đọc định dạng Puffin của một engine Iceberg thật.

## 5. Khó khăn và cách xử lý

Lần chạy đầu trong sandbox dừng với `PermissionError [WinError 5]` khi Python và pytest tạo hoặc đọc thư mục tạm. Có thể tái hiện bằng lệnh smoke hoặc pytest trong sandbox Windows với cùng giới hạn quyền ghi. Codex chạy lại sau khi được cấp quyền truy cập thư mục tạm. Smoke và toàn bộ 35 test sau đó chạy thành công.

## 6. Tự đánh giá và sử dụng AI

Đối chiếu [rubric](../../docs/RUBRIC.md), bằng chứng kỹ thuật đã chạy cho cả năm checkpoint, gồm ba mục bắt buộc M1, M3 và M4. S1 có hai test đạt và được ghi riêng ở phần bonus. Điểm chính thức phụ thuộc vào chấm bài và phần giải thích với TA.

Codex đã triển khai `template.py`, chạy kiểm thử, tạo log và manifest, rồi soạn bản báo cáo này từ các kết quả đó. Báo cáo ghi nhận lần kiểm chứng của Codex. Việc học viên tự chạy lại, đối chiếu kết quả và giải thích cách làm chưa được xác nhận. [Quy định sử dụng AI của Lab 19](../../docs/RULES.md)

## 7. Tài liệu tham khảo

- [README của Lab 19](../../README.md) — phạm vi dữ liệu và giới hạn mô phỏng.
- [Hướng dẫn học viên](../../docs/student_guide.md) — quy trình cho từng milestone và các lệnh kiểm tra.
- [Rubric](../../docs/RUBRIC.md) — điều kiện kỹ thuật và bằng chứng cần đối chiếu.
- [Engine được cấp](../../lab/src/lakehouse_engine.py) — hành vi của snapshot, catalog và bộ mô phỏng embedding.
