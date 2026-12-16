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

## ChemProt: 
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