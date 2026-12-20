; SPDX-License-Identifier: Apache-2.0
; Arithmetic and byte-level ownership obligations for a u8 -> u16 -> u8 view.
; p denotes the unchanged allocation's starting address. Keys are byte offsets.
; Each free symbol is arbitrary under the assumptions below.
(set-logic QF_AUFLIA)
(set-option :timeout 3000)
(declare-const p Int)
(declare-const n Int)
(define-fun ceiling64 () Int 18446744073709551616)
(assert (and (< 0 p) (<= 0 n) (< (* 2 n) ceiling64) (< (+ p n) ceiling64)))

; steps_to_alignment at byte stride one and mask 1 takes the missing-bits branch.
; (-p mod 2) is its low bit. gcd(2,1)=1 yields two source bytes per block.
(define-fun offset () Int (mod (- p) 2))
(define-fun available () Bool (<= offset n))
(define-fun s () Int (ite available offset n))
(define-fun k () Int (div (- n s) 2))
(define-fun e () Int (+ s (* 2 k)))
(define-fun valid-index ((x Int) (count Int)) Bool (and (<= 0 x) (< x count)))
(define-fun word-slot ((j Int)) Int (+ s (* 2 j)))

; A source byte has one owner identified by piece, local index and lane.
; For slice ends the only legal lane is 0. Piece 1 uses two distinct lanes.
(define-fun allowed ((piece Int) (j Int) (lane Int)) Bool
  (or (and (= piece 0) (valid-index j s) (= lane 0))
      (and (= piece 1) (valid-index j k) (valid-index lane 2))
      (and (= piece 2) (valid-index j (- n e)) (= lane 0))))
(define-fun slot ((piece Int) (j Int) (lane Int)) Int
  (ite (= piece 0) j
    (ite (= piece 1) (+ (word-slot j) lane) (+ e j))))
(define-fun part-of ((i Int)) Int (ite (< i s) 0 (ite (< i e) 1 2)))
(define-fun local-index ((i Int)) Int
  (ite (< i s) i (ite (< i e) (div (- i s) 2) (- i e))))
(define-fun lane-of ((i Int)) Int (ite (and (<= s i) (< i e)) (mod (- i s) 2) 0))
(declare-const piece Int)
(declare-const j Int)
(declare-const lane Int)
(declare-const other-piece Int)
(declare-const h Int)
(declare-const other-lane Int)
(declare-const i Int)
(declare-const start2 Int)
(declare-const count2 Int)
(define-fun byte ((x Int)) Bool (valid-index x 256))
(define-fun word ((x Int)) Bool (valid-index x 65536))
(define-fun combine ((lo Int) (hi Int)) Int (+ lo (* 256 hi)))
(define-fun low ((w Int)) Int (mod w 256))
(define-fun high ((w Int)) Int (div w 256))
(declare-const lo Int)
(declare-const hi Int)
(declare-const w Int)
(declare-const mem (Array Int Int))
(define-fun read16 ((a (Array Int Int)) (x Int)) Int
  (combine (select a x) (select a (+ x 1))))
(define-fun store16 ((a (Array Int Int)) (x Int) (v Int)) (Array Int Int)
  (store (store a x (low v)) (+ x 1) (high v)))
(define-fun updated () (Array Int Int) (store16 mem (word-slot j) w))

; The three final models are independent. Closing the loan reconstructs
; the byte at i by its *absolute* position relative to the middle.
(declare-const before (Array Int Int))
(declare-const middle (Array Int Int))
(declare-const after (Array Int Int))
(define-fun reconstruct ((x Int)) Int
  (ite (< x s) (select before x)
     (ite (< x e)
        (ite (= (mod (- x s) 2) 0)
           (low (select middle (div (- x s) 2)))
           (high (select middle (div (- x s) 2))))
        (select after (- x e)))))

; witness odd address, both flanks and three words
(push 1)
(assert (and (= p 4097) (= n 8) (= s 1) (= k 3) (= e 7)))
(check-sat)
(pop 1)
; witness complete aligned middle
(push 1)
(assert (and (= p 4096) (= n 8) (= s 0) (= k 4) (= e n)))
(check-sat)
(pop 1)
; witness empty fallback
(push 1)
(assert (and (= p 4097) (= n 0) (not available) (= s 0) (= k 0)))
(check-sat)
(pop 1)

; law bounds, exact byte extent and alignment when an aligned run is returned
(push 1)
(assert (not (and (<= 0 s) (<= s e) (<= e n) (< (- n e) 2)
                  (<= 0 k) (= (- e s) (* 2 k))
                  (< (+ p e) ceiling64) (< (* 4 k) ceiling64)
                  (=> available (= (mod (+ p s) 2) 0)))))
(check-sat)
(pop 1)
; law no alternative aligned starting index fits more complete words
(push 1)
(assert (and (<= 0 start2) (<= 0 count2) (= (mod (+ p start2) 2) 0)
             (<= (+ start2 (* 2 count2)) n) (> count2 k)))
(check-sat)
(pop 1)
; law every output byte lives within the input
(push 1)
(assert (and (allowed piece j lane) (not (valid-index (slot piece j lane) n))))
(check-sat)
(pop 1)
; law no output pieces, words or lanes duplicate a byte
(push 1)
(assert (and (allowed piece j lane) (allowed other-piece h other-lane)
             (= (slot piece j lane) (slot other-piece h other-lane))
             (not (and (= piece other-piece) (= j h) (= lane other-lane)))))
(check-sat)
(pop 1)
; law every input byte has an output owner
(push 1)
(assert (and (valid-index i n)
             (not (and (allowed (part-of i) (local-index i) (lane-of i))
                       (= (slot (part-of i) (local-index i) (lane-of i)) i)))))
(check-sat)
(pop 1)
; law every u16 read starts aligned and covers two addressable bytes
(push 1)
(assert (and (valid-index j k)
             (not (and (= (mod (+ p (word-slot j)) 2) 0)
                       (<= 0 (word-slot j)) (< (+ (word-slot j) 1) n)))))
(check-sat)
(pop 1)
; law taking a shared view and restoring it preserves both original bytes
(push 1)
(assert (and (byte lo) (byte hi)
             (not (and (word (combine lo hi)) (= (low (combine lo hi)) lo)
                       (= (high (combine lo hi)) hi)))))
(check-sat)
(pop 1)
; law any possible replacement u16 restores two valid bytes with identical value
(push 1)
(assert (and (word w)
             (not (and (byte (low w)) (byte (high w)) (= (combine (low w) (high w)) w)))))
(check-sat)
(pop 1)
; law writing one word cannot affect another word
(push 1)
(assert (and (word w) (valid-index j k) (valid-index h k)
             (not (= (read16 updated (word-slot h))
                     (ite (= h j) w (read16 mem (word-slot h)))))))
(check-sat)
(pop 1)
; law writing one word cannot affect its flanks or any unrelated memory
(push 1)
(assert (and (word w) (valid-index j k)
             (or (< i (word-slot j)) (> i (+ (word-slot j) 1)))
             (distinct (select updated i) (select mem i))))
(check-sat)
(pop 1)
; law closing a writable loan restores the actual final prefix and suffix
(push 1)
(assert (and (allowed piece j lane) (distinct piece 1)
             (distinct (reconstruct (slot piece j lane))
                       (ite (= piece 0) (select before j) (select after j)))))
(check-sat)
(pop 1)
; law closing a writable loan preserves every final word through the byte model
(push 1)
(assert (and (valid-index j k) (word (select middle j))
             (not (and (byte (reconstruct (word-slot j)))
                       (byte (reconstruct (+ (word-slot j) 1)))
                       (= (combine (reconstruct (word-slot j))
                                   (reconstruct (+ (word-slot j) 1))) (select middle j))))))
(check-sat)
(pop 1)

; fault start one byte too early at an odd address
(push 1)
(assert (and (= p 4097) (= n 8) (valid-index 0 k) (distinct (mod (+ p (- s 1)) 2) 0)))
(check-sat)
(pop 1)
; fault extra word consumes the suffix or overruns
(push 1)
(assert (and (= n 8) (= p 4097) (> (+ s (* 2 (+ k 1))) n)))
(check-sat)
(pop 1)
; fault stride one grants two owners the same byte
(push 1)
(assert (and (valid-index j k) (valid-index h k) (distinct j h) (= (+ s j 1) (+ s h))))
(check-sat)
(pop 1)
; fault swapped store corrupts a non-symmetric word
(push 1)
(assert (and (valid-index j k) (= w 258)
             (distinct (read16 (store (store mem (word-slot j) (high w))
                                      (+ (word-slot j) 1) (low w)) (word-slot j)) w)))
(check-sat)
(pop 1)
; fault rebuilding from stale source bytes loses the final mutable write
(push 1)
(assert (and (valid-index j k) (= (select middle j) 258)
             (= (select mem (word-slot j)) 0) (= (select mem (+ (word-slot j) 1)) 0)
             (distinct (read16 mem (word-slot j)) (select middle j))))
(check-sat)
(pop 1)
