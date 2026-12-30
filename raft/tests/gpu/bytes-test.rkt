#lang racket/base

(require (only-in racket/match match-define)
         ;; whole-module: define-runtime-path needs bindings only-in strips
         racket/runtime-path
         (only-in rackunit check-equal? check-exn check-true)
         (only-in "../../array.rkt"
                  bytes->device-array
                  device-array->bytes
                  device-matrix
                  dtype
                  layout
                  numel
                  shape)
         (only-in "../../compat.rkt" bytes->device-vector device-vector->bytes)
         (only-in "../../private/array.rkt"
                  buffer->device-array
                  canonical-strides
                  device-array-buffer
                  read-array
                  write-array!)
         (only-in "../../private/dtype.rkt" dtype-itemsize dtypes)
         (only-in "../../private/foreign/host.rkt" host-slice)
         (only-in "../../private/foreign/memory.rkt" buffer-drop-count)
         (only-in "../../unsafe.rkt" device-array-release! with-release)
         (only-in "../private/collect.rkt" collect-until drain-finalizers! settled-count)
         (only-in "../private/exit-run.rkt" run-exit-program)
         (only-in "../private/gpu.rkt" test-gpu)
         (only-in "../private/probe.rkt" probe-pool-used test-pools)
         (only-in "../private/raft-error.rkt" check-raft-error)
         (only-in "../private/synced.rkt" synced?))

(define-runtime-path programs "../fixtures/bytes-programs.rktd")

(define MiB (* 1024 1024))
(define generator (make-pseudo-random-generator))

(define (random-bytes n)
  (define bs (make-bytes n))
  (for ([i (in-range n)])
    (bytes-set! bs i (random 256 generator)))
  bs)

(define (patterned-bytes n)
  (define tile (random-bytes 65521))
  (define bs (make-bytes n))
  (for ([start (in-range 0 n (bytes-length tile))])
    (bytes-copy! bs start tile 0 (min (bytes-length tile) (- n start))))
  bs)

(define special-bits
  (hasheqv 4 '(#x7fa00001 #xffa00001
                          #x7fc12345
                          #xffc00000
                          #x80000000
                          #x00000001
                          #x7f800000
                          #xff800000)
           8 '(#x7ff4000000000001 #xfff4000000000001
                                  #x7ff8000012345678
                                  #xfff8000000000000
                                  #x8000000000000000
                                  #x0000000000000001
                                  #x7ff0000000000000
                                  #xfff0000000000000)))

(define (little-endian n size)
  (apply bytes
         (for/list ([i (in-range size)])
           (bitwise-bit-field n (* 8 i) (* 8 (add1 i))))))

(define (special-elements size count)
  (define specials
    (for/list ([bits (in-list (hash-ref special-bits size))])
      (little-endian bits size)))
  (define filler
    (for/list ([_ (in-range (max 0 (- count (length specials))))])
      (random-bytes size)))
  (for/list ([element (in-list (append specials filler))]
             [_ (in-range count)])
    element))

(define (append-elements elements)
  (apply bytes-append elements))

(define (column-major elements rows cols)
  (define held (list->vector elements))
  (for*/list ([j (in-range cols)]
              [i (in-range rows)])
    (vector-ref held (+ (* i cols) j))))

(define (store a bs)
  (write-array! 'store a bs))

(define (column-matrix element-type rows cols bs)
  (store (device-matrix rows cols #:dtype element-type #:layout 'col-major) bs))

(define (raw-storage a)
  (read-array 'raw-storage a (make-bytes (* (numel a) (dtype-itemsize (dtype a))))))

(define shapes '((0) (1) (9) (0 3) (3 0) (0 0) (1 1) (1 9) (9 1) (3 4) (37 41)))
(define matrix-extents '(0 1 2 3 9 33 70))

(test-gpu "bytes become the array's storage and come back, bit for bit, in every dtype and shape"
  (for* ([d (in-list dtypes)]
         [extents (in-list shapes)])
    (define label (format "~a ~a" d extents))
    (define bs (append-elements (special-elements (dtype-itemsize d) (apply * extents))))
    (define a (bytes->device-array bs extents #:dtype d))
    (check-equal? (list (shape a) (dtype a) (layout a)) (list extents d 'row-major) label)
    (check-equal? (raw-storage a) bs label)
    (check-equal? (device-array->bytes a) bs label)))

(test-gpu "a column-major matrix gives its row-major bytes, bit for bit"
  (for* ([d (in-list dtypes)]
         [rows (in-list matrix-extents)]
         [cols (in-list matrix-extents)])
    (define elements (special-elements (dtype-itemsize d) (* rows cols)))
    (define m (column-matrix d rows cols (append-elements (column-major elements rows cols))))
    (check-equal? (device-array->bytes m)
                  (append-elements elements)
                  (format "~a ~a×~a" d rows cols))))

(define (part-of whole offset extents order)
  (buffer->device-array (device-array-buffer whole)
                        offset
                        extents
                        (canonical-strides order extents)
                        (dtype whole)
                        'device))

(test-gpu "an array that starts inside its buffer gives only its own bytes"
  (for ([d (in-list dtypes)])
    (define size (dtype-itemsize d))
    (define elements (special-elements size 20))
    (define whole (bytes->device-array (append-elements elements) '(20) #:dtype d))
    (define middle
      (for/list ([i (in-range 5 17)])
        (list-ref elements i)))
    (check-equal? (device-array->bytes (part-of whole (* 5 size) '(12) 'row-major))
                  (append-elements middle))
    (check-equal? (device-array->bytes (part-of whole (* 5 size) '(3 4) 'row-major))
                  (append-elements middle))
    (check-equal? (device-array->bytes (part-of whole (* 5 size) '(3 4) 'col-major))
                  (append-elements (column-major middle 4 3)))))

(test-gpu "strides in neither layout are refused, not read as if they were contiguous"
  (define whole (bytes->device-array (make-bytes 48) '(12) #:dtype 'int32))
  (define every-other
    (buffer->device-array (device-array-buffer whole) 0 '(2 2) '(6 2) 'int32 'device))
  (check-raft-error 'logic
                    "device-array->bytes: unsupported strides: neither row-major nor col-major"
                    (lambda () (device-array->bytes every-other))))

(test-gpu "#:start skips a prefix of any length, and bytes past the array are left alone"
  (define elements (special-elements 8 6))
  (define bs (append-elements elements))
  (for ([start (in-list '(0 1 7 8 13))])
    (define padded (bytes-append (make-bytes start 255) bs #"after"))
    (define a (bytes->device-array padded '(2 3) #:dtype 'float64 #:start start))
    (check-equal? (device-array->bytes a) bs (number->string start)))
  (check-equal? (shape (bytes->device-array #"abc" '(0 5) #:dtype 'int64 #:start 3)) '(0 5)))

(define refusals
  '((#"1234567" (2)
                float32
                0
                "float32 elements of shape (2) take 8 bytes from #:start 0, but there are only 7")
    (#"12345678" (2)
                 float64
                 0
                 "float64 elements of shape (2) take 16 bytes from #:start 0, but there are only 8")
    (#"12345678" (2 1)
                 int32
                 1
                 "int32 elements of shape (2 1) take 8 bytes from #:start 1, but there are only 8")
    (#"" (0 3)
         int32
         1
         "int32 elements of shape (0 3) take 0 bytes from #:start 1, but there are only 0")
    (#"12345678" (1) int32 -1 "#:start is -1; expected a byte offset")
    (#"12345678" (1) int32 0.0 "#:start is 0.0; expected a byte offset")
    (#"12345678"
     (4611686018427387904 4)
     int32
     0
     "int32 elements of shape (4611686018427387904 4) take 73786976294838206464 bytes from #:start 0, but there are only 8")
    (#""
     (9223372036854775808 0)
     int32
     0
     "the shape is '(9223372036854775808 0); expected one or two extents, each from 0 to 2^63 - 1")
    (#"" (-2 -2)
         int32
         0
         "the shape is '(-2 -2); expected one or two extents, each from 0 to 2^63 - 1")
    (#"1234" (-1) int32 0 "the shape is '(-1); expected one or two extents, each from 0 to 2^63 - 1")
    (#"1234" (1.0)
             int32
             0
             "the shape is '(1.0); expected one or two extents, each from 0 to 2^63 - 1")
    (#"1234" () int32 0 "the shape is '(); expected one or two extents, each from 0 to 2^63 - 1")
    (#"1234" (1 1 1)
             int32
             0
             "the shape is '(1 1 1); expected one or two extents, each from 0 to 2^63 - 1")
    (#"1234" 1 int32 0 "the shape is 1; expected one or two extents, each from 0 to 2^63 - 1")
    (#"1234" (1) float16 0 "unsupported dtype float16; expected float32, float64, int32 or int64")))

(test-pools "what the bytes cannot fill is refused before the GPU allocates"
  (drain-finalizers!)
  (for ([refusal (in-list refusals)])
    (match-define (list bs extents d start message) refusal)
    (define before (probe-pool-used 0))
    (check-raft-error 'logic
                      (string-append "bytes->device-array: " message)
                      (lambda () (bytes->device-array bs extents #:dtype d #:start start)))
    (check-equal? (probe-pool-used 0) before message)))

(test-pools "a released array is refused before anything is allocated, one with no elements too"
  (for* ([extents (in-list '((4) (0) (3 4) (0 4)))]
         [order (in-list '(row-major col-major))])
    (define a
      (if (= (length extents) 1)
          (bytes->device-array (make-bytes 64) extents #:dtype 'int32)
          (apply device-matrix extents #:dtype 'int32 #:layout order)))
    (device-array-release! a)
    (define before (settled-count (lambda () (probe-pool-used 0))))
    (check-raft-error 'logic
                      "device-array: used after its release"
                      (lambda () (device-array->bytes a)))
    (check-equal? (probe-pool-used 0) before (format "~a ~a" extents order))))

(define (repeating step)
  (thread (lambda ()
            (let loop ()
              (step)
              (sleep 0)
              (loop)))))

(define (minor-collection)
  (collect-garbage 'minor))

(define (every-other-element bs first)
  (define half (make-bytes (quotient (bytes-length bs) 2)))
  (for ([k (in-range 0 (bytes-length half) 4)])
    (bytes-copy! half k bs (+ first (* 2 k)) (+ first (* 2 k) 4)))
  half)

(test-gpu "arrays of several pieces come back whole while another thread collects garbage"
  (with-release ([_collector (repeating minor-collection) kill-thread])
    (for ([size (in-list '(4194296 4194304 4194312 8388608 8388616))])
      (define bs (patterned-bytes size))
      (define a (bytes->device-array bs (list (quotient size 8)) #:dtype 'float64))
      (check-true (equal? (device-array->bytes a) bs) (format "~a" size))
      (check-true (equal? (raw-storage a) bs) (format "storage ~a" size)))
    (define bs (patterned-bytes (* 9 MiB)))
    (define columns (column-matrix 'float32 2 (quotient (bytes-length bs) 8) bs))
    (check-true (equal? (device-array->bytes columns)
                        (bytes-append (every-other-element bs 0) (every-other-element bs 4))))))

(define (turns-during thunk)
  (define turns 0)
  (define (count-turn)
    (set! turns (add1 turns)))
  (with-release ([_counter (repeating count-turn) kill-thread])
    (sleep 0)
    (define before turns)
    (thunk)
    (- turns before)))

(test-gpu "another thread runs after every 4 MiB, in both directions"
  (define bs (make-bytes (* 32 MiB)))
  (define shape (list (* 8 MiB)))
  (define a (bytes->device-array bs shape #:dtype 'float32))
  (define conversions
    `((upload ,(lambda () (bytes->device-array bs shape #:dtype 'float32)))
      (download ,(lambda () (device-array->bytes a)))
      (vector-upload ,(lambda () (bytes->device-vector bs #:dtype 'float32)))
      (vector-download ,(lambda () (device-vector->bytes a)))))
  (for ([conversion (in-list conversions)])
    (match-define (list name convert) conversion)
    (define turns (turns-during convert))
    (check-true (>= turns 7) (format "~a: ~a turns" name turns))))

(test-gpu "both directions work in atomic mode, past the first 4 MiB"
  (for ([name (in-list '(atomic-upload atomic-download))])
    (define-values (code out lines) (run-exit-program name #:fixture programs))
    (check-equal? (list code out) '(0 "#t") (format "~a: ~a" name lines))))

(define (release-once-allocated a size)
  (collect-garbage)
  (define idle (current-memory-use))
  (thread (lambda ()
            (let loop ()
              (when (< (- (current-memory-use) idle) size)
                (sleep 0)
                (loop)))
            (device-array-release! a))))

(test-gpu "an array released midway through its download is refused at the next piece"
  (define size (* 32 MiB))
  (define a (bytes->device-array (make-bytes size) (list (quotient size 4)) #:dtype 'float32))
  (with-release ([_releaser (release-once-allocated a (quotient size 2)) kill-thread])
    (check-raft-error 'logic
                      "device-array: used after its release"
                      (lambda () (device-array->bytes a)))))

(define (stop-by-custodian! custodian _worker)
  (custodian-shutdown-all custodian))

(define (stop-by-kill! _custodian worker)
  (kill-thread worker))

(define (stop-by-break! _custodian worker)
  (break-thread worker))

(define stops `((break ,stop-by-break!) (kill ,stop-by-kill!) (custodian ,stop-by-custodian!)))

(define (stopped-midway convert stop!)
  (define idle (probe-pool-used 0))
  (define finished? #f)
  (define custodian (make-custodian))
  (define worker
    (parameterize ([current-custodian custodian])
      (thread (lambda ()
                (with-handlers ([exn:break? void])
                  (convert)
                  (set! finished? #t))))))
  (let loop ()
    (when (and (thread-running? worker) (<= (probe-pool-used 0) idle))
      (sleep 0)
      (loop)))
  (define held (- (probe-pool-used 0) idle))
  (stop! custodian worker)
  (check-true (synced? (thread-dead-evt worker) 10))
  (list (not finished?) (>= held (* 32 MiB))))

(define (memory-returns? baseline)
  (collect-until (lambda () (<= (probe-pool-used 0) baseline))))

(test-pools "a break, a kill or a custodian shutdown midway leaves no device memory behind"
  (define bs (make-bytes (* 32 MiB)))
  (define columns (device-matrix 1024 8192 #:layout 'col-major))
  (define conversions
    `((upload ,(lambda () (bytes->device-array bs '(1024 8192) #:dtype 'float32)))
      (download ,(lambda () (device-array->bytes columns)))))
  (for* ([conversion (in-list conversions)]
         [stop (in-list stops)])
    (match-define (list name convert) conversion)
    (match-define (list how stop!) stop)
    (define label (format "~a ~a" name how))
    (drain-finalizers!)
    (define baseline (settled-count (lambda () (probe-pool-used 0))))
    (check-equal? (stopped-midway convert stop!) '(#t #t) label)
    (check-true (memory-returns? baseline) label))
  (check-equal? (numel columns) (* 1024 8192)))

(test-gpu "the row-major copy is freed at the return, without the collector"
  (define columns (device-matrix 1024 4096 #:layout 'col-major))
  (drain-finalizers!)
  (define before (settled-count buffer-drop-count))
  (device-array->bytes columns)
  (check-equal? (- (settled-count buffer-drop-count) before) 1)
  (check-equal? (layout columns) 'col-major))

(test-gpu "a break midway frees the row-major copy at once, without the collector"
  (define columns (device-matrix 1024 8192 #:layout 'col-major))
  (drain-finalizers!)
  (define before (settled-count buffer-drop-count))
  (define stopped (stopped-midway (lambda () (device-array->bytes columns)) stop-by-break!))
  (check-equal? stopped '(#t #t))
  (check-equal? (- (settled-count buffer-drop-count) before) 1)
  (check-equal? (layout columns) 'col-major))

(test-gpu "device-vector->bytes still takes only a vector"
  (check-exn #rx"match-define" (lambda () (device-vector->bytes (device-matrix 2 2)))))

(test-gpu "a slice of host memory cannot reach past it"
  (define bs (make-bytes 8))
  (for ([range (in-list '((0 9) (8 1) (-1 4) (4 -1)))])
    (match-define (list start count) range)
    (check-exn #rx"^host-slice: the slice is outside the host memory"
               (lambda () (host-slice bs start count))
               (format "~a" range))))
