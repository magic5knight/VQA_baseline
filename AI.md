# AI.md – Hướng dẫn cho AI

Tài liệu này giúp AI nắm bắt ngữ cảnh dự án **Visual Question Answering (VQA)** dựa trên dataset VizWiz, để hỗ trợ sửa code, mở rộng tính năng và trả lời câu hỏi chính xác.

---

## Tổng quan dự án

- **Mục tiêu:** Hệ thống VQA trả lời câu hỏi về ảnh, nhắm tới [VizWiz VQA Challenge](https://vizwiz.org/tasks-and-datasets/vqa/).
- **Phương pháp:** Fixed vocabulary – chọn câu trả lời từ bộ từ vựng cố định (không sinh text). Dùng CLIP để trích đặc trưng ảnh và câu hỏi, sau đó dùng linear layers để dự đoán câu trả lời.
- **Dataset:** [VizWiz](https://vizwiz.org/tasks-and-datasets/vqa/) (~20k train, ~4k val, ~8k test cặp ảnh–câu hỏi).
- **Kết quả:** Có submission chính thức, xếp hạng 4 với accuracy 54%, hạng 2 về answerability.

---

## Cấu trúc thư mục (VizWiz)

```
Visual-Question-Answering/
├── VizWiz/
│   ├── __init__.py
│   ├── data/              # Dữ liệu, script tiền xử lý, config
│   ├── models/            # Kiến trúc mô hình + weights
│   │   ├── vqa_model.py       # VQAModel (CLIP + linear layers)
│   │   └── Saved_Models/      # model.pth, encoder .pkl
│   ├── training/          # Huấn luyện
│   │   └── notebook.ipynb
│   ├── evaluation/        # Đánh giá mô hình
│   └── inference/         # Web app, API, CLI suy luận
│       ├── app.py             # Flask app
│       ├── templates/
│       │   └── index.html
│       └── static/
│           ├── styles.css
│           └── script.js
├── requirements.txt
├── Dockerfile
├── README.md
├── AI.md
├── .gitignore
└── LaTeX_Paper/
    └── main.tex
```

---

## Thành phần chính

| Thành phần | Mô tả |
|------------|-------|
| `VizWiz/models/vqa_model.py` | Lớp `VQAModel`: CLIP (ViT-L/14@336px) frozen, linear layers cho answer, answer_type, answerability. Hỗ trợ `train_model`, `validation_step`, `test_step`, `test_model`, `save_model`, `load_model`. |
| `VizWiz/models/Saved_Models/` | Chứa `model.pth`, `answer_onehotencoder.pkl`, `answer_type_onehotencoder.pkl`. Bắt buộc có để chạy inference. |
| `VizWiz/inference/app.py` | Flask app: route `/` (giao diện), `/predict` (POST nhận ảnh + câu hỏi → JSON `{answer, answer_type, answerability}`). |
| `VizWiz/training/notebook.ipynb` | Notebook huấn luyện, EDA, tiền xử lý dữ liệu. |

---

## Công nghệ sử dụng

- **Python 3.x** – PyTorch, CLIP, Flask, scikit-learn, PIL, numpy, matplotlib
- **Backbone:** CLIP `ViT-L/14@336px`, frozen
- **Framework:** Flask (web), PyTorch (training & inference)
- **Deployment:** Docker hoặc chạy trực tiếp với Python

---

## Luồng hoạt động

1. **Inference (web):** Người dùng upload ảnh hoặc nhập URL ảnh + câu hỏi → `app.py` gọi `model.test_model()` → decode bằng OneHotEncoder → trả JSON.
2. **Training:** Dữ liệu VizWiz → chọn ground truth theo policy (most frequent, Levenshtein) → one-hot encode (vocab 5410) → train với `VQAModel.train_model()`.
3. **Evaluation:** Dùng metrics VizWiz (accuracy, answerability – average precision).

---

## Cách chạy ứng dụng

**Docker (khuyến nghị):**
```bash
docker build -t vqa-flask-app .
docker run -p 5000:5000 vqa-flask-app
```

**Python:**
```bash
pip install -r requirements.txt
set FLASK_APP=VizWiz.inference.app
python -m flask run
# hoặc: python -m VizWiz.inference.app
```

Truy cập: http://localhost:5000

---

## Các hằng số quan trọng

- `NUM_CLASSES = 5410` – kích thước từ vựng câu trả lời
- `MODEL_NAME = "ViT-L/14@336px"` – tên CLIP model
- `hidden_size = 512` – kích thước ẩn của linear layers
- Encoder file: `answer_onehotencoder.pkl`, `answer_type_onehotencoder.pkl` (tên có thể hơi khác trong README của Saved_Models)

---

## Hướng dẫn cho AI khi hỗ trợ dự án

- Đọc kỹ yêu cầu trước khi sửa code; ưu tiên mã rõ ràng, dễ bảo trì.
- Import mô hình: `from VizWiz.models.vqa_model import VQAModel`.
- Đường dẫn đến Saved_Models: dùng `os.path.join(BASE_DIR, "models", "Saved_Models", ...)` từ `VizWiz/inference/app.py`; `BASE_DIR` là `VizWiz/`.
- Không thay đổi `NUM_CLASSES`, `MODEL_NAME`, `hidden_size` trừ khi thay đổi mô hình hoặc vocab.
- Tham khảo thêm [README.md](README.md) và [Less Is More paper](https://arxiv.org/abs/2206.05281) cho kiến trúc và huấn luyện.
