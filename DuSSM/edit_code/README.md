# Code chỉnh sửa cho DuSSM
Ngoài những điểm yếu, mismatch so với paper nhóm đã điều chỉnh số epoch cho phù hợp với tài nguyên tính toán hiện có 

## Dataset 
Dataset được sử dụng là dataset mà paper đã cung cấp và dataset riêng của nhóm. Dataset được paper cung cấp được dùng để kiểm tra bản sửa so với paper gốc. Còn dataset của nhóm được dùng để đánh giá công bằng giữa các mô hình khác như PubMedBERT và BioLinkBert. Hai dataset này đều được gắn trên github. 

## DDI-2013 (edit_DDI.py): 
Configurations: Giữ nguyên 6 configs mặc định của public code (xem trong edit_DDI), chỉ chỉnh sửa số epoch từ 18 thành 10 để phù hợp với hạn chế của Kaggle. 

Lưu ý: trước khi chạy cần download Mamba và CNN trước
 
Command: !pip install causal-conv1d mamba-ssm --no-build-isolation

Ví dụ command để chạy trên Kaggle (cũng chính là command mà nhóm đã dùng để chạy): python "$SCRIPT" --data_dir "$DATA_DIR" --out_dir "$OUT_DIR" --tag "version_name"    --seed 42  --dropout 0.3  --lr 2e-5. 

Thay DATA_DIR bằng dataset muốn chạy, của paper hoặc của nhóm. 

## DDI-2013 — so sánh encoder và đầu phân loại (2×2)

[`ddi_encoder_2x2.py`](ddi_encoder_2x2.py) chạy 12 lượt từ thí nghiệm trong
`dussm change encoder.ipynb`. Mỗi encoder (PubMedBERT-base, BioLinkBERT-base)
được ghép với hai đầu phân loại và chạy với các seed 41, 42, 43.

| Đầu phân loại | Đặc trưng đưa vào MLP |
| --- | --- |
| `plain` | CLS và hai vector tại [E1], [E2] sau Linear + GELU |
| `dussm` | CLS và đầu ra CNN, Mamba tại [E1], [E2] sau khi chạy hai nhánh song song |

Cả hai dùng `@DRUG$` để ẩn tên thuốc, đóng băng embedding gốc cùng 6 lớp đầu
của BERT và học riêng 4 vector marker. Learning rate cho BERT, đầu phân loại và
marker lần lượt là 2e-5, 1e-4 và 1e-3. Batch size 32, độ dài tối đa 300 token,
dropout 0,3, tối đa 10 epoch, early stopping sau 6 epoch không cải thiện trên dev.
Checkpoint và ngưỡng đều chọn trên dev. Chỉ số chính là micro-F1 của 4 lớp dương
với dự đoán argmax trên test.

Khi dùng `--variant dussm`, CNN dùng BatchNorm1d và giữ các vị trí padding ở
đầu vào hai nhánh như notebook. Chạy `edit_DDI.py` không truyền `--variant`
vẫn dùng bản trước với LayerNorm, mask padding và MarkerEmbeddingAdapter.

### Chạy từ thư mục gốc của repo

Cần Python, PyTorch, transformers, numpy, pandas, scipy, scikit-learn và tqdm.
Đầu `dussm` cần GPU CUDA và cài thêm `causal-conv1d`, `mamba-ssm` như hướng dẫn ở trên.

Để dùng dữ liệu của notebook, trỏ `--data` đến thư mục chứa `ddi_train.csv`,
`ddi_val.csv`, `ddi_test.csv` trong `huyenah/ddi-2013-dataset`. Ví dụ trên Kaggle

```bash
python DuSSM/edit_code/ddi_encoder_2x2.py --data /kaggle/input/datasets/huyenah/ddi-2013-dataset --out_dir /kaggle/working/results_2x2
```

Để chạy một cấu hình với file ZIP có sẵn trong repo

```bash
python DuSSM/edit_code/ddi_encoder_2x2.py --data our_datasets/ddi.zip --out_dir runs/ddi_zip --encoder PubMedBERT --head plain --seeds 41
```

Bỏ các bộ lọc `--encoder`, `--head`, `--seeds` để chạy cả 12 lượt. Script chuẩn bị
TSV, gộp marker của các thực thể rời rạc và kiểm tra nhãn. Mỗi lượt lưu xác suất,
nhãn và `summary_<Encoder>_<head>_Seed<seed>.json`. Chạy lại cùng lệnh sẽ bỏ qua
các lượt đã có kết quả. Dùng thư mục đầu ra riêng cho mỗi bộ dữ liệu.

Để tổng hợp mà không train, bỏ `--data`. Có thể dùng `--previous` để đọc thêm
một thư mục chứa JSON từ phiên trước. Khi trùng lượt, script ưu tiên `--out_dir`.

```bash
python DuSSM/edit_code/ddi_encoder_2x2.py --out_dir runs/session_2 --previous runs/session_1
```

`scores_2x2.csv` lưu điểm theo seed và cách dự đoán. Màn hình hiển thị trung bình,
độ lệch chuẩn mẫu, chênh lệch theo seed chung và tương tác giữa encoder với đầu
phân loại. Chỉ tổng hợp riêng các JSON cũ của notebook vì chúng thiếu mã băm dữ liệu.

### Kết quả

| Encoder | Micro-F1 argmax · plain | Micro-F1 argmax · dussm |
| --- | ---: | ---: |
| PubMedBERT | 81,40 ± 2,28 | 82,87 ± 1,07 |
| BioLinkBERT | 82,12 ± 1,21 | 80,76 ± 0,62 |

[Bảng đầy đủ](../results/DDI_encoder_2x2.txt) dùng tập test **5.743 dòng**.


Chạy kiểm thử trên CPU với `python -m pytest -q DuSSM/edit_code/test_ddi_encoder_2x2.py`.

## ChemProt(edit_ChemProt.py): 
Configuration: Sử dụng seed 42, learning rate 2e-5, dropout 0.3. Đây là những tham số default trong bản public và khớp với paper. 

## GAD (edit_GAD.py): 
Configuration: Sử 10 fold-cross validation learning rate 2e-5, dropout 0.3, epoch 10. Do dataset có độ lớn vừa phải nên giữ lại được epoch như trong paper. 

Command dùng để chạy: 
    !python gad_fixed.py \
    --model_path microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
    --data_dir {Data Directory} \
    --output_dir {Ouput Directory} \
   
## Ablation: 
Kết quả của hai file ablation "edit_DDI_remove_CNN", "edit_DDI_remove_Mamba" được lưu riền ở folder ablation_results. 