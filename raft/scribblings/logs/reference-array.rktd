((define samples
   '((5.1 3.5 1.4 0.2) (4.9 3.0 1.4 0.2) (7.0 3.2 4.7 1.4) (6.4 3.2 4.5 1.5)))
 (values "")
 ""
 "")
((define X (list*->device-matrix samples #:dtype 'float32)) (values "") "" "")
((define out (device-matrix 1000 128)) (values "") "" "")
((list (shape out) (dtype out) (layout out))
 (values "'((1000 128) float32 row-major)\n")
 ""
 "")
((define (distance-matrix data k)
   (match-define (list n _) (shape data))
   (device-matrix n k #:dtype (dtype data)))
 (values "")
 ""
 "")
((define distances (distance-matrix X 3)) (values "") "" "")
((list (shape distances) (dtype distances))
 (values "'((4 3) float32)\n")
 ""
 "")
((with-device-resources
  ((r (device-resources)))
  (define coefficients
    (device-matrix 3 2 #:dtype 'float64 #:layout 'col-major #:resources r))
  (list (layout coefficients) (strides coefficients)))
 (values "'(col-major (1 3))\n")
 ""
 "")
((device-matrix 2 2 #:dtype 'float16)
 (raise
  "device-matrix: unsupported dtype float16; expected float32, float64, int32 or int64")
 ""
 "")
((define (centroid-matrix k data #:resources (r (current-device-resources)))
   (device-matrix
    k
    (second (shape data))
    #:resources
    r
    #:who
    'centroid-matrix))
 (values "")
 ""
 "")
((define finished (with-device-resources ((r (device-resources))) r))
 (values "")
 ""
 "")
((centroid-matrix 3 X #:resources finished)
 (raise "centroid-matrix: the device resources on device 0 were released")
 ""
 "")
((define labels (device-vector (first (shape X)) #:dtype 'int32))
 (values "")
 ""
 "")
((list (shape labels) (dtype labels) (strides labels))
 (values "'((4) int32 (1))\n")
 ""
 "")
((define weights (device-vector 4 #:dtype 'float64)) (values "") "" "")
((list (numel weights) (dtype weights)) (values "'(4 float64)\n") "" "")
((define (per-column m) (device-vector (second (shape m)) #:dtype (dtype m)))
 (values "")
 ""
 "")
((shape (per-column X)) (values "'(4)\n") "" "")
((device-array? X) (values "#t\n") "" "")
((device-array? labels) (values "#t\n") "" "")
((device-array? samples) (values "#f\n") "" "")
((define (on-device data)
   (if (device-array? data) data (list*->device-matrix data #:dtype 'float32)))
 (values "")
 ""
 "")
((eq? (on-device X) X) (values "#t\n") "" "")
((shape (on-device '((1.0 2.0)))) (values "'(1 2)\n") "" "")
((count device-array? (list X labels samples)) (values "2\n") "" "")
((device-matrix? X) (values "#t\n") "" "")
((device-matrix? labels) (values "#f\n") "" "")
((define (kmeans-input? v)
   (and (device-matrix? v)
        (eq? (layout v) 'row-major)
        (memq (dtype v) '(float32 float64))
        #t))
 (values "")
 ""
 "")
((kmeans-input? X) (values "#t\n") "" "")
((kmeans-input? (contiguous X #:layout 'col-major)) (values "#f\n") "" "")
((define (row-count a) (if (device-matrix? a) (first (shape a)) 1))
 (values "")
 ""
 "")
((map row-count (list X labels)) (values "'(4 1)\n") "" "")
((device-vector? labels) (values "#t\n") "" "")
((device-vector? X) (values "#f\n") "" "")
((define (->racket a)
   (if (device-vector? a) (device-vector->list a) (device-matrix->list* a)))
 (values "")
 ""
 "")
((->racket (list->device-vector '(1 2 3))) (values "'(1 2 3)\n") "" "")
((->racket (list*->device-matrix '((1 2) (3 4))))
 (values "'((1 2) (3 4))\n")
 ""
 "")
((define (weights-fit? w m)
   (and (device-vector? w) (= (first (shape w)) (first (shape m)))))
 (values "")
 ""
 "")
((weights-fit? weights X) (values "#t\n") "" "")
((weights-fit? labels (device-matrix 5 2)) (values "#f\n") "" "")
((shape X) (values "'(4 4)\n") "" "")
((shape labels) (values "'(4)\n") "" "")
((shape (triplets->device-csr-matrix '(0 2) '(1 3) '(1.5 -3.0) #:shape '(3 4)))
 (values "'(3 4)\n")
 ""
 "")
((match-define (list n d) (shape X)) (values "") "" "")
((define centroids (device-matrix 3 d)) (values "") "" "")
((list n d (shape centroids)) (values "'(4 4 (3 4))\n") "" "")
((define (same-shape? a b) (equal? (shape a) (shape b))) (values "") "" "")
((same-shape? X (contiguous X #:layout 'col-major)) (values "#t\n") "" "")
((same-shape? X centroids) (values "#f\n") "" "")
((dtype X) (values "'float32\n") "" "")
((dtype labels) (values "'int32\n") "" "")
((dtype (list*->device-csr-matrix '((0 1.5)) #:dtype 'float32))
 (values "'float32\n")
 ""
 "")
((define (scratch-like a)
   (match-define (list rows cols) (shape a))
   (device-matrix rows cols #:dtype (dtype a)))
 (values "")
 ""
 "")
((dtype (scratch-like (list*->device-matrix '((1 2)) #:dtype 'int32)))
 (values "'int32\n")
 ""
 "")
((map
  dtype
  (list
   (list->device-vector '(1 2 3))
   (list->device-vector '(1 2.5))
   (list->device-vector '(1/2))))
 (values "'(int64 float64 float64)\n")
 ""
 "")
((layout X) (values "'row-major\n") "" "")
((layout (contiguous X #:layout 'col-major)) (values "'col-major\n") "" "")
((define column (device-matrix 5 1 #:layout 'col-major)) (values "") "" "")
((list (strides column) (layout column) (layout labels))
 (values "'((1 5) row-major row-major)\n")
 ""
 "")
((contiguous? column #:layout 'col-major) (values "#t\n") "" "")
((for
  ((a (list X labels)))
  (printf "~a ~a ~a\n" (dtype a) (shape a) (layout a)))
 (values "")
 "float32 (4 4) row-major\nint32 (4) row-major\n"
 "")
((strides X) (values "'(4 1)\n") "" "")
((strides (contiguous X #:layout 'col-major)) (values "'(1 4)\n") "" "")
((strides (device-matrix 0 4)) (values "'(0 0)\n") "" "")
((define (element-index a i j)
   (+ (* i (first (strides a))) (* j (second (strides a)))))
 (values "")
 ""
 "")
((element-index X 2 1) (values "9\n") "" "")
((element-index (contiguous X #:layout 'col-major) 2 1) (values "6\n") "" "")
((define (byte-strides a)
   (define size (if (memq (dtype a) '(float32 int32)) 4 8))
   (map (lambda (s) (* s size)) (strides a)))
 (values "")
 ""
 "")
((byte-strides X) (values "'(16 4)\n") "" "")
((numel X) (values "16\n") "" "")
((numel labels) (values "4\n") "" "")
((define (megabytes a)
   (define size (if (memq (dtype a) '(float32 int32)) 4 8))
   (/ (* (numel a) size) (* 1024 1024.0)))
 (values "")
 ""
 "")
((megabytes out) (values "0.48828125\n") "" "")
((define (mean-of v)
   (if (zero? (numel v))
     +nan.0
     (/ (apply + (device-vector->list v)) (numel v))))
 (values "")
 ""
 "")
((mean-of (list->device-vector '(1.0 2.0 4.5))) (values "2.5\n") "" "")
((mean-of (list->device-vector '())) (values "+nan.0\n") "" "")
((contiguous? X) (values "#t\n") "" "")
((contiguous? X #:layout 'col-major) (values "#f\n") "" "")
((contiguous? (contiguous X #:layout 'col-major) #:layout 'col-major)
 (values "#t\n")
 ""
 "")
((define one-feature
   (list*->device-matrix '((5.1) (4.9) (7.0)) #:dtype 'float32))
 (values "")
 ""
 "")
((list (contiguous? one-feature) (contiguous? one-feature #:layout 'col-major))
 (values "'(#t #t)\n")
 ""
 "")
((eq? (contiguous one-feature #:layout 'col-major) one-feature)
 (values "#t\n")
 ""
 "")
((define (require-fortran-order m)
   (unless (contiguous? m #:layout 'col-major)
     (error 'least-squares "expected a col-major matrix, given ~a" (layout m)))
   m)
 (values "")
 ""
 "")
((shape (require-fortran-order (contiguous X #:layout 'col-major)))
 (values "'(4 4)\n")
 ""
 "")
((shape (require-fortran-order one-feature)) (values "'(3 1)\n") "" "")
((require-fortran-order X)
 (raise "least-squares: expected a col-major matrix, given row-major")
 ""
 "")
((define Xf (contiguous X #:layout 'col-major)) (values "") "" "")
((list (layout Xf) (strides Xf)) (values "'(col-major (1 4))\n") "" "")
((equal? (device-matrix->list* Xf) (device-matrix->list* X))
 (values "#t\n")
 ""
 "")
((eq? (contiguous Xf #:layout 'col-major) Xf) (values "#t\n") "" "")
((eq? (contiguous X) X) (values "#t\n") "" "")
((define Xr (contiguous Xf)) (values "") "" "")
((list (layout Xr) (kmeans-input? Xr)) (values "'(row-major #t)\n") "" "")
((contiguous
  (list*->device-matrix '((1 2 3) (4 5 6)) #:dtype 'int32)
  #:layout
  'col-major)
 (values
  "#<device-matrix int32[2×3] col-major cuda:0\n [[1 2 3]\n  [4 5 6]]>\n")
 ""
 "")
((define order (list->device-vector '(2 0 0) #:dtype 'int32))
 (values "")
 ""
 "")
((gather X order)
 (values
  "#<device-matrix float32[3×4] row-major cuda:0\n [[7.0 3.2 4.7 1.4]\n  [5.1 3.5 1.4 0.2]\n  [5.1 3.5 1.4 0.2]]>\n")
 ""
 "")
((device-vector->list (gather (list->device-vector '(10 20 30)) order))
 (values "'(30 10 10)\n")
 ""
 "")
((define by-petal
   (sort (range 4) < #:key (lambda (i) (third (list-ref samples i)))))
 (values "")
 ""
 "")
((gather X (list->device-vector by-petal #:dtype 'int32))
 (values
  "#<device-matrix float32[4×4] row-major cuda:0\n [[5.1 3.5 1.4 0.2]\n  [4.9 3.0 1.4 0.2]\n  [6.4 3.2 4.5 1.5]\n  [7.0 3.2 4.7 1.4]]>\n")
 ""
 "")
((define centroids
   (list*->device-matrix
    '((5.0 3.25 1.4 0.2) (6.7 3.2 4.6 1.45))
    #:dtype
    'float32))
 (values "")
 ""
 "")
((gather centroids (list->device-vector '(0 0 1 1) #:dtype 'int32))
 (values
  "#<device-matrix float32[4×4] row-major cuda:0\n [[ 5.0 3.25  1.4  0.2]\n  [ 5.0 3.25  1.4  0.2]\n  [ 6.7  3.2  4.6 1.45]\n  [ 6.7  3.2  4.6 1.45]]>\n")
 ""
 "")
((gather X (list->device-vector '(1 4) #:dtype 'int32))
 (raise "gather: indices: entry 1 is 4, outside [0, 4)")
 ""
 "")
((gather X (list->device-vector '(-1) #:dtype 'int32))
 (raise "gather: indices: entry 0 is -1, outside [0, 4)")
 ""
 "")
((select X (list->device-vector '(1 0 0 1) #:dtype 'int32))
 (values
  "#<device-matrix float32[2×4] row-major cuda:0\n [[5.1 3.5 1.4 0.2]\n  [6.4 3.2 4.5 1.5]]>\n")
 ""
 "")
((shape (select X (list->device-vector '(0 0 0 0) #:dtype 'int32)))
 (values "'(0 4)\n")
 ""
 "")
((define labels (list->device-vector '(0 -1 1 1) #:dtype 'int32))
 (values "")
 ""
 "")
((define clustered (compare labels '>= 0)) (values "") "" "")
((list
  (device-vector->list (select labels clustered))
  (shape (select X clustered)))
 (values "'((0 1 1) (3 4))\n")
 ""
 "")
((define fold (list->device-vector '(0 1 0 1) #:dtype 'int32))
 (values "")
 ""
 "")
((define training (select X (compare fold '= 0))) (values "") "" "")
((define held-out (select X fold)) (values "") "" "")
((list (shape training) (shape held-out)) (values "'((2 4) (2 4))\n") "" "")
((select X (list->device-vector '(1 0 1) #:dtype 'int32))
 (raise "select: mask: expected 4 elements, got 3")
 ""
 "")
((device-vector->list (compare labels '>= 0)) (values "'(1 0 1 1)\n") "" "")
((compare X '< 3.0)
 (values
  "#<device-matrix int32[4×4] row-major cuda:0\n [[0 0 1 1]\n  [0 0 1 1]\n  [0 0 0 1]\n  [0 0 0 1]]>\n")
 ""
 "")
((define petals (list->device-vector (map third samples) #:dtype 'float32))
 (values "")
 ""
 "")
((select X (compare petals '> 4.0))
 (values
  "#<device-matrix float32[2×4] row-major cuda:0\n [[7.0 3.2 4.7 1.4]\n  [6.4 3.2 4.5 1.5]]>\n")
 ""
 "")
((apply + (device-vector->list (compare labels '= 1))) (values "2\n") "" "")
((apply + (device-vector->list (compare petals '> 4.0))) (values "2\n") "" "")
((compare labels '< 3000000000)
 (raise "compare: 3000000000 does not fit int32")
 ""
 "")
((compare labels '>= 0.5)
 (raise "compare: 0.5 does not fit int32 exactly")
 ""
 "")
((compare labels '>= 1.0)
 (values "#<device-vector int32[4] cuda:0 [0 0 1 1]>\n")
 ""
 "")
((list->device-vector '(3 1 4 1 5))
 (values "#<device-vector int64[5] cuda:0 [3 1 4 1 5]>\n")
 ""
 "")
((list->device-vector '(0.25 0.5) #:dtype 'float32)
 (values "#<device-vector float32[2] cuda:0 [0.25  0.5]>\n")
 ""
 "")
((device-vector->list (list->device-vector '(1/2 1/4 3)))
 (values "'(0.5 0.25 3.0)\n")
 ""
 "")
((list->device-vector '(1 2+3i))
 (raise "list->device-vector: cannot infer a dtype: 2+3i is not a real number")
 ""
 "")
((list->device-vector '(3000000000) #:dtype 'int32)
 (raise "list->device-vector: 3000000000 does not fit int32")
 ""
 "")
((define assigned (list->device-vector '(0 2 1 2) #:dtype 'int32))
 (values "")
 ""
 "")
((list (dtype assigned) (shape assigned)) (values "'(int32 (4))\n") "" "")
((define (fit-labels labels)
   (list->device-vector labels #:dtype 'int32 #:who 'fit-labels))
 (values "")
 ""
 "")
((fit-labels '(0 1 3000000000))
 (raise "fit-labels: 3000000000 does not fit int32")
 ""
 "")
((device-vector->list assigned) (values "'(0 2 1 2)\n") "" "")
((define (cluster-sizes labels k)
   (define all (device-vector->list labels))
   (for/list ((c (in-range k))) (count (lambda (l) (= l c)) all)))
 (values "")
 ""
 "")
((cluster-sizes assigned 3) (values "'(1 1 2)\n") "" "")
((device-vector->list (list->device-vector '(0.1 0.5) #:dtype 'float32))
 (values "'(0.10000000149011612 0.5)\n")
 ""
 "")
((list*->device-matrix '((1 2) (3 4)))
 (values "#<device-matrix int64[2×2] row-major cuda:0\n [[1 2]\n  [3 4]]>\n")
 ""
 "")
((list*->device-matrix samples #:dtype 'float32 #:layout 'col-major)
 (values
  "#<device-matrix float32[4×4] col-major cuda:0\n [[5.1 3.5 1.4 0.2]\n  [4.9 3.0 1.4 0.2]\n  [7.0 3.2 4.7 1.4]\n  [6.4 3.2 4.5 1.5]]>\n")
 ""
 "")
((define lines '("5.1,3.5,1.4,0.2" "7.0,3.2,4.7,1.4")) (values "") "" "")
((define parsed
   (for/list
    ((line (in-list lines)))
    (map string->number (string-split line ","))))
 (values "")
 ""
 "")
((shape (list*->device-matrix parsed #:dtype 'float32))
 (values "'(2 4)\n")
 ""
 "")
((list*->device-matrix '((1 2 3) (4 5 6) (7 8)))
 (raise "list*->device-matrix: row 2 has 2 elements, but row 0 has 3: '(7 8)")
 ""
 "")
((define schema '(sepal-length sepal-width petal-length petal-width))
 (values "")
 ""
 "")
((define (table->device-matrix rows)
   (list*->device-matrix
    rows
    #:cols
    (length schema)
    #:dtype
    'float32
    #:who
    'table->device-matrix))
 (values "")
 ""
 "")
((shape (table->device-matrix '())) (values "'(0 4)\n") "" "")
((table->device-matrix '((5.1 3.5 1.4)))
 (raise
  "table->device-matrix: row 0 has 3 elements, but #:cols is 4: '(5.1 3.5 1.4)")
 ""
 "")
((device-matrix->list* (list*->device-matrix '((1 2) (3 4))))
 (values "'((1 2) (3 4))\n")
 ""
 "")
((device-matrix->list*
  (list*->device-matrix '((1 2) (3 4)) #:layout 'col-major))
 (values "'((1 2) (3 4))\n")
 ""
 "")
((define found (list*->device-matrix '((5.0 3.4) (6.6 3.0)) #:dtype 'float64))
 (values "")
 ""
 "")
((for
  ((row (in-list (device-matrix->list* found))) (c (in-naturals)))
  (printf "cluster ~a: ~a\n" c (string-join (map ~a row) " ")))
 (values "")
 "cluster 0: 5.0 3.4\ncluster 1: 6.6 3.0\n"
 "")
((flvector->device-vector (flvector 0.5 1.5 2.5))
 (values "#<device-vector float64[3] cuda:0 [0.5 1.5 2.5]>\n")
 ""
 "")
((define roots (for/flvector ((i (in-range 5))) (flsqrt (->fl i))))
 (values "")
 ""
 "")
((flvector->device-vector roots #:dtype 'float32)
 (values
  "#<device-vector float32[5] cuda:0 [      0.0       1.0 1.4142135 1.7320508       2.0]>\n")
 ""
 "")
((device-vector->list
  (flvector->device-vector (flvector 0.7 2.2 -1.5) #:dtype 'int64))
 (values "'(0 2 -1)\n")
 ""
 "")
((device-vector->flvector (flvector->device-vector (flvector 1.0 2.0)))
 (values "(flvector 1.0 2.0)\n")
 ""
 "")
((device-vector->flvector (list->device-vector '(0.1) #:dtype 'float32))
 (values "(flvector 0.10000000149011612)\n")
 ""
 "")
((device-vector->flvector (list->device-vector '(1 2 3)))
 (values "(flvector 1.0 2.0 3.0)\n")
 ""
 "")
((define v (device-vector->flvector (list->device-vector '(3.0 4.0))))
 (values "")
 ""
 "")
((flsqrt (for/fold ((sum 0.0)) ((x (in-flvector v))) (fl+ sum (fl* x x))))
 (values "5.0\n")
 ""
 "")
((define packed
   (apply
    bytes-append
    (for/list
     ((x (in-list '(1.0 2.0 3.0 4.0))))
     (real->floating-point-bytes x 4 #f))))
 (values "")
 ""
 "")
((bytes->device-array packed '(2 2) #:dtype 'float32)
 (values
  "#<device-matrix float32[2×2] row-major cuda:0\n [[1.0 2.0]\n  [3.0 4.0]]>\n")
 ""
 "")
((define contents (bytes-append #"MAT1" packed)) (values "") "" "")
((bytes->device-array contents '(4) #:dtype 'float32 #:start 4)
 (values "#<device-vector float32[4] cuda:0 [1.0 2.0 3.0 4.0]>\n")
 ""
 "")
((bytes->device-array (subbytes contents 0 12) '(4) #:dtype 'float32 #:start 4)
 (raise
  "bytes->device-array: float32 elements of shape (4) take 16 bytes from #:start 4, but there are only 12")
 ""
 "")
((device-array->bytes (list*->device-matrix '((1 2) (3 4)) #:dtype 'int32))
 (values "#\"\\1\\0\\0\\0\\2\\0\\0\\0\\3\\0\\0\\0\\4\\0\\0\\0\"\n")
 ""
 "")
((define columns
   (list*->device-matrix '((1 2) (3 4)) #:dtype 'int32 #:layout 'col-major))
 (values "")
 ""
 "")
((device-array->bytes columns)
 (values "#\"\\1\\0\\0\\0\\2\\0\\0\\0\\3\\0\\0\\0\\4\\0\\0\\0\"\n")
 ""
 "")
((define tagged-nan (integer->integer-bytes 2143363909 4 #f #f))
 (values "")
 ""
 "")
((define tagged (bytes->device-array tagged-nan '(1) #:dtype 'float32))
 (values "")
 ""
 "")
((device-vector->list tagged) (values "'(+nan.0)\n") "" "")
((equal? (device-array->bytes tagged) tagged-nan) (values "#t\n") "" "")
((define G
   (list*->device-csr-matrix
    '((0 1.5 0 0) (0 0 0 0) (2 0 0 -3))
    #:dtype
    'float32))
 (values "")
 ""
 "")
(G
 (values
  "#<device-csr-matrix float32 [3×4] nnz=3 index=int32 cuda:0\n (0 1) 1.5\n (2 0) 2.0\n (2 3) -3.0>\n")
 ""
 "")
((define indptr (list->device-vector '(0 2 2 3) #:dtype 'int32))
 (values "")
 ""
 "")
((define indices (list->device-vector '(3 0 1) #:dtype 'int32))
 (values "")
 ""
 "")
((define vals (list->device-vector '(0.5 1.0 2.0) #:dtype 'float32))
 (values "")
 ""
 "")
((define A (device-csr-matrix indptr indices vals #:shape '(3 4)))
 (values "")
 ""
 "")
((device-csr-matrix->list* A)
 (values "'((1.0 0.0 0.0 0.5) (0.0 0.0 0.0 0.0) (0.0 2.0 0.0 0.0))\n")
 ""
 "")
((eq? (csr-indices A) indices) (values "#t\n") "" "")
((define (knn-graph neighbours distances n-fit)
   (match-define (list n k) (shape neighbours))
   (device-csr-matrix
    (list->device-vector (range 0 (add1 (* n k)) k) #:dtype 'int32)
    (list->device-vector
     (append* (device-matrix->list* neighbours))
     #:dtype
     'int32)
    (list->device-vector
     (append* (device-matrix->list* distances))
     #:dtype
     'float32)
    #:shape
    (list n n-fit)))
 (values "")
 ""
 "")
((define knn
   (knn-graph
    (list*->device-matrix '((1 2) (0 2) (1 0)) #:dtype 'int32)
    (list*->device-matrix '((0.5 1.0) (0.5 0.75) (0.75 1.0)) #:dtype 'float32)
    3))
 (values "")
 ""
 "")
((device-csr-matrix->triplets knn)
 (values
  "'(0 0 1 1 2 2)\n"
  "'(1 2 0 2 1 0)\n"
  "'(0.5 1.0 0.5 0.75 0.75 1.0)\n")
 ""
 "")
((device-csr-matrix
  (list->device-vector '(0 3 2 3) #:dtype 'int32)
  indices
  vals
  #:shape
  '(3 4))
 (raise "device-csr-matrix: indptr: entry 2 (2) is less than entry 1 (3)")
 ""
 "")
((device-csr-matrix
  indptr
  (list->device-vector '(3 0 7) #:dtype 'int32)
  vals
  #:shape
  '(3 4))
 (raise "device-csr-matrix: indices: entry 2 is 7, outside [0, 4)")
 ""
 "")
((device-csr-matrix
  indptr
  (list->device-vector '(3 0 1) #:dtype 'int64)
  vals
  #:shape
  '(3 4))
 (raise "device-csr-matrix: indices: expected int32, as indptr is, got int64")
 ""
 "")
((device-csr-matrix? G) (values "#t\n") "" "")
((device-csr-matrix? X) (values "#f\n") "" "")
((device-array? G) (values "#f\n") "" "")
((define (->dense a)
   (cond
    ((device-csr-matrix? a) (device-csr-matrix->list* a))
    (else (device-matrix->list* a))))
 (values "")
 ""
 "")
((->dense G)
 (values "'((0.0 1.5 0.0 0.0) (0.0 0.0 0.0 0.0) (2.0 0.0 0.0 -3.0))\n")
 ""
 "")
((->dense (list*->device-matrix '((1.0 2.0)))) (values "'((1.0 2.0))\n") "" "")
((map shape (filter device-csr-matrix? (list X G (csr-indptr G))))
 (values "'((3 4))\n")
 ""
 "")
((device-vector->list (csr-indptr G)) (values "'(0 1 1 3)\n") "" "")
((device-vector->list (csr-indices G)) (values "'(1 0 3)\n") "" "")
((device-vector->list (csr-data G)) (values "'(1.5 2.0 -3.0)\n") "" "")
((define p (device-vector->list (csr-indptr G))) (values "") "" "")
((map - (cdr p) (drop-right p 1)) (values "'(1 0 2)\n") "" "")
((dtype (csr-indices G)) (values "'int32\n") "" "")
((dtype (csr-indptr (list*->device-csr-matrix '((1 0)) #:index-dtype 'int64)))
 (values "'int64\n")
 ""
 "")
((nnz G) (values "3\n") "" "")
((nnz (list*->device-csr-matrix '((0 0) (0 0)))) (values "0\n") "" "")
((/ (nnz G) (apply * (shape G))) (values "1/4\n") "" "")
((nnz
  (device-csr-matrix
   (list->device-vector '(0 2) #:dtype 'int32)
   (list->device-vector '(1 1) #:dtype 'int32)
   (list->device-vector '(1.0 -1.0))
   #:shape
   '(1 2)))
 (values "2\n")
 ""
 "")
((nnz (triplets->device-csr-matrix '(0 0) '(1 1) '(1.0 -1.0) #:shape '(1 2)))
 (values "1\n")
 ""
 "")
((device-csr-matrix->list* G)
 (values "'((0.0 1.5 0.0 0.0) (0.0 0.0 0.0 0.0) (2.0 0.0 0.0 -3.0))\n")
 ""
 "")
((list*->device-csr-matrix '((0 1) (2 0)) #:index-dtype 'int64)
 (values
  "#<device-csr-matrix float64 [2×2] nnz=2 index=int64 cuda:0\n (0 1) 1.0\n (1 0) 2.0>\n")
 ""
 "")
((list*->device-csr-matrix '((1 2) (3)))
 (raise "list*->device-csr-matrix: row 1 has 1 element, but row 0 has 2: '(3)")
 ""
 "")
((nnz (list*->device-csr-matrix (vector (vector 0 1.0) (vector 0 0))))
 (values "1\n")
 ""
 "")
((define (one-hot labels k)
   (list*->device-csr-matrix
    (for/list
     ((l (in-list labels)))
     (for/list ((c (in-range k))) (if (= c l) 1.0 0.0)))
    #:cols
    k))
 (values "")
 ""
 "")
((list (shape (one-hot '(0 2) 3)) (shape (one-hot '() 3)))
 (values "'((2 3) (0 3))\n")
 ""
 "")
((device-csr-matrix->list* G)
 (values "'((0.0 1.5 0.0 0.0) (0.0 0.0 0.0 0.0) (2.0 0.0 0.0 -3.0))\n")
 ""
 "")
((device-csr-matrix->list*
  (device-csr-matrix
   (list->device-vector '(0 3) #:dtype 'int32)
   (list->device-vector '(1 0 1) #:dtype 'int32)
   (list->device-vector '(0.5 2.0 0.25))
   #:shape
   '(1 2)))
 (values "'((2.0 0.75))\n")
 ""
 "")
((device-csr-matrix->list* (list*->device-csr-matrix '(() () ())))
 (values "'(() () ())\n")
 ""
 "")
((define edges '((0 1) (1 2) (2 0) (2 1))) (values "") "" "")
((define adjacency
   (triplets->device-csr-matrix
    (map first edges)
    (map second edges)
    (make-list (length edges) 1.0)
    #:shape
    '(3 3)))
 (values "")
 ""
 "")
((device-csr-matrix->list* adjacency)
 (values "'((0.0 1.0 0.0) (0.0 0.0 1.0) (1.0 1.0 0.0))\n")
 ""
 "")
((device-csr-matrix->triplets
  (triplets->device-csr-matrix
   '(1 0 1)
   '(2 0 2)
   '(0.5 3.0 0.25)
   #:shape
   '(2 3)))
 (values "'(0 1)\n" "'(0 2)\n" "'(3.0 0.75)\n")
 ""
 "")
((triplets->device-csr-matrix '(0 3) '(0 1) '(1.0 2.0) #:shape '(3 3))
 (raise "triplets->device-csr-matrix: triplet 1 has row 3, outside [0, 3)")
 ""
 "")
((device-csr-matrix->triplets G)
 (values "'(0 2 2)\n" "'(1 0 3)\n" "'(1.5 2.0 -3.0)\n")
 ""
 "")
((define-values (rs cs xs) (device-csr-matrix->triplets G)) (values "") "" "")
((device-csr-matrix->list*
  (triplets->device-csr-matrix rs cs xs #:shape (shape G)))
 (values "'((0.0 1.5 0.0 0.0) (0.0 0.0 0.0 0.0) (2.0 0.0 0.0 -3.0))\n")
 ""
 "")
((define-values
  (sources _targets _weights)
  (device-csr-matrix->triplets adjacency))
 (values "")
 ""
 "")
((for/list ((r (in-range 3))) (count (lambda (s) (= s r)) sources))
 (values "'(1 1 2)\n")
 ""
 "")
