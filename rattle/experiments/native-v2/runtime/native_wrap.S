.text
.global candidate_copy
.type candidate_copy,@function
candidate_copy:
.incbin "copy.bin"
.size candidate_copy, .-candidate_copy
.global candidate_fill
.type candidate_fill,@function
candidate_fill:
.incbin "fill.bin"
.size candidate_fill, .-candidate_fill
.global candidate_compare
.type candidate_compare,@function
candidate_compare:
.incbin "compare.bin"
.size candidate_compare, .-candidate_compare
.section .note.GNU-stack,"",@progbits
