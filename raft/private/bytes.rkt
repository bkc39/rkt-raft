#lang racket/base

(require (only-in ffi/unsafe/atomic in-atomic-mode?)
         (only-in racket/match match)
         (only-in "array.rkt"
                  allocate-array
                  array-buffer-handle
                  contiguous-array
                  device-array-dtype
                  has-layout?
                  numel
                  read-array
                  reinterpreted
                  release-array!
                  write-array!)
         (only-in "dtype.rkt" dtype-itemsize dtypes)
         (only-in "exn.rkt" raise-raft)
         (only-in "foreign/host.rkt" host-slice)
         (only-in "resource.rkt" with-release))

(provide download-bytes
         upload-bytes)

(define piece-bytes (* 4 1024 1024))

;; A piece is copied in atomic mode, and a run of foreign calls uses up too
;; little of the thread's time slice to be preempted, so each piece yields. A
;; caller already in atomic mode cannot: a yield there ends the process.
(define (for-pieces size copy)
  (for ([start (in-range 0 size piece-bytes)])
    (unless (or (zero? start) (in-atomic-mode?))
      (sleep 0))
    (copy start (min piece-bytes (- size start)))))

(define (itemsize a)
  (dtype-itemsize (device-array-dtype a)))

(define (array-bytes a)
  (* (numel a) (itemsize a)))

(define (read-pieces who a)
  (define size (array-bytes a))
  (define out (make-bytes size))
  (for-pieces size
              (lambda (start count)
                (read-array who a (host-slice out start count) (quotient start (itemsize a)))))
  out)

(define (write-pieces! who a bs first)
  (for-pieces
   (array-bytes a)
   (lambda (start count)
     (write-array! who a (host-slice bs (+ first start) count) (quotient start (itemsize a)))))
  a)

(define same-size-integer (hasheqv 4 'int32 8 'int64))

;; RAFT transposes a float matrix with cuBLAS arithmetic, which rewrites the
;; bits of NaNs; it moves integers unchanged.
(define (as-integers a)
  (reinterpreted a (hash-ref same-size-integer (itemsize a))))

(define (download-bytes who a)
  (array-buffer-handle a)
  (if (has-layout? a 'row-major)
      (read-pieces who a)
      (with-release #:who
                    who
                    ([rows (contiguous-array who (as-integers a) 'row-major) release-array!])
        (read-pieces who rows))))

(define (extent? n)
  (and (exact-nonnegative-integer? n) (< n (expt 2 63))))

(define (require-shape who shape)
  (match shape
    [(or (list (? extent?)) (list (? extent?) (? extent?))) (void)]
    [_
     (raise-raft who
                 'logic
                 "the shape is ~e; expected one or two extents, each from 0 to 2^63 - 1"
                 shape)]))

(define (require-held who dtype shape bs start)
  (unless (exact-nonnegative-integer? start)
    (raise-raft who 'logic "#:start is ~e; expected a byte offset" start))
  (define needed (* (apply * shape) (dtype-itemsize dtype)))
  (unless (<= (+ start needed) (bytes-length bs))
    (raise-raft who
                'logic
                "~a elements of shape ~a take ~a bytes from #:start ~a, but there are only ~a"
                dtype
                shape
                needed
                start
                (bytes-length bs))))

(define (upload-bytes who resources dtype shape bs start)
  (require-shape who shape)
  (when (memq dtype dtypes)
    (require-held who dtype shape bs start))
  (write-pieces! who (allocate-array who resources dtype 'row-major shape) bs start))
