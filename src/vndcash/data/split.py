"""[STACK 01 - Nguyễn Đức Thịnh] Chia tập Train/Val/Test chống rò rỉ dữ liệu.

Input:
    - metadata_df (pd.DataFrame): Bảng chứa image_path, label_path, note_id, is_hard_case.
    - ratios (tuple): Tỷ lệ chia (0.70, 0.15, 0.15).
Output:
    - stratified_group_split(...) -> pd.DataFrame: Thêm cột 'split' đảm bảo
      train_ids.isdisjoint(val_ids) và train_ids.isdisjoint(test_ids).
    - materialize_yolo_dataset(...) -> None: Sao chép ảnh & nhãn sang data/processed/yolo_dataset/.
"""
