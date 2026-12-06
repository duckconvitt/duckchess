<div align="center">

<img src="backend/app/desktop/assets/duckchess-logo.png" alt="duckchess logo" width="96" />

# duckchess

**Trợ lý phân tích cờ vua thời gian thực, chơi từ ảnh chụp & luyện 100+ puzzle chiến thuật trên Windows**

![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?style=flat-square&logo=windows)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![UI](https://img.shields.io/badge/UI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white)
![Engine](https://img.shields.io/badge/Engine-Stockfish%20Local-black?style=flat-square)

</div>

> [!NOTE]
> **Phạm vi sử dụng:** Học tập, phân tích ván đấu, bình luận và luyện tập ngoại tuyến. Không dùng để gian lận trong các ván đấu trực tuyến có xếp hạng.

---

## Tải về & Cài đặt nhanh (Windows 10/11)

Không cần cài Python hay cấu hình phức tạp — chỉ cần 3 bước:

1. Truy cập mục **[Releases (Bản phát hành mới nhất)](https://github.com/duckconvitt/duckchess/releases/latest)** và tải file **`duckchess-Setup.exe`**.
2. Mở file vừa tải để cài đặt *(nếu Windows hiện thông báo bảo vệ SmartScreen, bấm **More info** → **Run anyway**)*.
3. Mở biểu tượng **duckchess** ngoài màn hình Desktop và sử dụng ngay!

> Muốn tìm phiên bản cũ hơn (v1.0.0, v1.1)? Xem toàn bộ lịch sử tại **[trang Releases](https://github.com/duckconvitt/duckchess/releases)**.

---

## Tính năng chính

| Tab | Chức năng nổi bật |
|---|---|
| **1. Theo dõi trực tiếp** | Tự nhận diện bàn cờ 8×8 và tự thu nhỏ cửa sổ khi bấm Đồng bộ; tự học đa dạng giao diện bàn cờ / quân cờ; điều chỉnh **Realtime Elo** để học; hỗ trợ 44 khai cuộc Trắng/Đen; thông báo tự động khi có phiên bản mới; phân loại chính xác nước hy sinh Thiên tài (`!!`); hiển thị **Eval Bar** và mũi tên trực tiếp trên bàn cờ. |
| **2. Chơi từ ảnh chụp** | Chụp bàn cờ, tải ảnh hoặc dán `Ctrl+V` để tiếp tục ván đấu ngay lập tức. Hỗ trợ **Đấu với máy** (Elo 1350 / 1700 / 2200 / Max, máy tự đi + premove) và **Máy tự đánh 2 bên** (`▶` / `⏸`). |
| **3. Học & Chiến thuật** | • **Đòn chiến thuật**: 8 chủ đề (Đòn đôi, Ghim quân, Xiên quân, Chiếu mở, Đánh lạc hướng, Chiếu hết, Hy sinh, Tàn cuộc).<br>• **100 Puzzle** (Dễ / Trung bình / Nâng cao) đã kiểm chứng bằng Stockfish, khóa tiến độ theo thứ tự, gợi ý từng bước đến đáp án và giải thích tiếng Việt. |

---

## Luồng xử lý thời gian thực

```mermaid
flowchart LR
    A[Chọn vùng bàn cờ] --> B[MSS Chụp màn hình]
    B --> C[OpenCV Nhận diện 64 ô]
    C --> D[python-chess Kiểm tra hợp lệ]
    D --> E[Stockfish Cục bộ]
    E --> F[Cửa sổ duckchess luôn nổi]
```

- **Tự nhận diện & học giao diện:** Tự nhận diện bàn cờ 8×8, tự thu nhỏ cửa sổ khi bấm Đồng bộ và tự học nhiều chủ đề bàn cờ / bộ quân.
- **Phân tích phục vụ học tập:** Realtime Elo, 40 sách khai cuộc Trắng/Đen, phân loại chính xác nước hy sinh Thiên tài (`!!`), cùng Eval Bar và mũi tên hiển thị trực tiếp trên bàn cờ.
- **Tự phục hồi thông minh:** Chống rung khung hình, bỏ qua hiệu ứng ô sáng/báo chiếu, tự đồng bộ lại khi bỏ lỡ nước đi nhanh hoặc phát hiện bàn khai cuộc mới.
- **Khớp FEN an toàn:** Mọi kết quả từ Stockfish đều gắn kèm FEN; mũi tên cũ không bao giờ hiển thị nhầm lên thế cờ mới.

---

## Cài đặt & Chạy nhanh

Yêu cầu: **Windows 10/11**, **Python 3.11+**, **Node.js 20+** và **PowerShell**.

```powershell
# 1. Cài đặt môi trường & tải Stockfish tự động
.\scripts\setup.ps1

# 2. Mở ứng dụng desktop
.\scripts\start.ps1
```

### Các lệnh khác

```powershell
# Chạy kiểm thử tự động
.\scripts\test.ps1

# Đóng gói file .exe độc lập (dist\duckchess\duckchess.exe)
.\scripts\build-desktop.ps1
```

---

## Cấu trúc dự án

```text
duckchess/
├── backend/
│   ├── app/
│   │   ├── desktop/        # Giao diện PySide6 (Live, Chơi từ ảnh, Chiến thuật & 100 Puzzle)
│   │   ├── capture/        # Chụp màn hình MSS & xử lý vùng bàn cờ
│   │   ├── vision/         # Hiệu chỉnh template & nhận diện 64 ô (OpenCV)
│   │   ├── engine/         # Giao tiếp Stockfish UCI cục bộ
│   │   ├── game/           # Trạng thái ván đấu & luật cờ (python-chess)
│   │   └── realtime/       # Điều phối pipeline thời gian thực
│   └── tests/              # Bộ kiểm thử tự động (pytest)
├── frontend/               # Giao diện web phụ trợ kiểm thử API
├── scripts/                # Setup, chạy, kiểm thử và đóng gói .exe
├── duckchess.ico           # Icon ứng dụng
└── THIRD_PARTY_NOTICES.md  # Thông tin giấy phép Stockfish (GPLv3)
```
