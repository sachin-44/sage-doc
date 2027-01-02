# Human check of the automatic labels (2 January 2027)

- File: `labels_author_and_friend.csv`, received 2 Jan 2027. The author reported that he and a friend labelled the answers together and rechecked them.
  One joint label per answer, so agreement between people cannot be measured. The file was not the tool's own export (no times).
- All 219 counted answers were labelled (the plan of 29 Dec allowed this). Scored once with `annotation/analyse_annotations.py::errors`, weights from the key.
- Automatic label wrong: 15.6% [10.3, 21.4] (Ambiguous and Cannot tell left out, 21 answers). Labelled right by the rule but wrong by people: 17.8% [9.5, 27.6].
  Labelled wrong by the rule but right by people: 14.2% [7.9, 21.1]. First look 13.4% [6.5, 21.4], last look 17.9% [10.3, 26.3]: no clear difference.
- The benchmark's own reference was marked wrong for 8 of 219 answers.
- Describe it as "checked by the author with one helper, working together". Never as independent validation.
