# Ruff audit

The CI lint gate selects E4, E7, E9 and F on src/cub_pipeline and tests. The formatter checks those same paths. These checks are independent of the broader local audit below.

The broader Ruff scan of the full private source and test tree produced 12 findings under the local rule set. This is a recorded inventory. The source snapshot was preserved. One listed historical module, src/train_cnn_extended.py, is outside this package.

- src/cub_pipeline/checkpoint.py:13:14: SIM115 Use a context manager for opening files
- src/cub_pipeline/config.py:111:13: TRY004 Prefer `TypeError` exception for invalid type
- src/cub_pipeline/data.py:68:13: TRY004 Prefer `TypeError` exception for invalid type
- src/cub_pipeline/experiment.py:38:26: UP017 [*] Use `datetime.UTC` alias
- src/data_utils.py:3:1: I001 [*] Import block is un-sorted or un-formatted
- src/data_utils.py:44:17: TRY004 Prefer `TypeError` exception for invalid type
- src/evaluate_cnn.py:6:1: I001 [*] Import block is un-sorted or un-formatted
- src/task1_svm.py:19:1: I001 [*] Import block is un-sorted or un-formatted
- src/task1_svm.py:21:1: I001 [*] Import block is un-sorted or un-formatted
- src/task2_dataset.py:3:1: I001 [*] Import block is un-sorted or un-formatted
- src/train_cnn.py:7:1: I001 [*] Import block is un-sorted or un-formatted
- src/train_cnn_extended.py:12:1: I001 [*] Import block is un-sorted or un-formatted
