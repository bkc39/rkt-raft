#lang racket/base

(require (only-in racket/bool implies)
         (only-in racket/list filter-map remove-duplicates)
         (only-in racket/match match match-define match-lambda)
         (only-in rackunit
                  check-eq?
                  check-equal?
                  check-exn
                  check-false
                  check-pred
                  check-true
                  test-case)
         (only-in "../../main.rkt"
                  raft-abi
                  raft-abi-cccl
                  raft-abi-cuda-runtime
                  raft-abi-handle-size
                  raft-abi-raft
                  raft-abi-resource-types
                  raft-abi-rmm
                  raft-abi-version
                  raft-abi?
                  raft-version))

(define public-names
  '(current-device-resources current-exit-wait
                             device-count
                             device-resources
                             device-resources?
                             exn:fail:raft
                             exn:fail:raft-kind
                             exn:fail:raft?
                             raft-abi
                             raft-abi-cccl
                             raft-abi-cuda-runtime
                             raft-abi-handle-size
                             raft-abi-raft
                             raft-abi-resource-types
                             raft-abi-rmm
                             raft-abi-version
                             raft-abi?
                             raft-version
                             resources-device
                             resources-sync!
                             struct:exn:fail:raft
                             with-device-resources))

(define array-names
  '(bytes->device-array compare
                        contiguous
                        contiguous?
                        csr-data
                        csr-indices
                        csr-indptr
                        device-array->bytes
                        device-array?
                        device-csr-matrix
                        device-csr-matrix->list*
                        device-csr-matrix->triplets
                        device-csr-matrix?
                        device-matrix
                        device-matrix->list*
                        device-matrix?
                        device-vector
                        device-vector->flvector
                        device-vector->list
                        device-vector?
                        dtype
                        flvector->device-vector
                        gather
                        layout
                        list*->device-csr-matrix
                        list*->device-matrix
                        list->device-vector
                        nnz
                        numel
                        select
                        shape
                        strides
                        triplets->device-csr-matrix))

(define compat-names
  '(array->device-array bytes->device-vector
                        device-array->array
                        device-array->list*
                        device-array->vector*
                        device-csr-matrix->list*
                        device-csr-matrix->triplets
                        device-matrix->list*
                        device-matrix->matrix
                        device-matrix->vector*
                        device-vector->bytes
                        device-vector->col-matrix
                        device-vector->f32vector
                        device-vector->f64vector
                        device-vector->flvector
                        device-vector->list
                        device-vector->row-matrix
                        device-vector->vector
                        f32vector->device-vector
                        f64vector->device-vector
                        flvector->device-vector
                        list*->device-array
                        list*->device-csr-matrix
                        list*->device-matrix
                        list->device-vector
                        matrix->device-matrix
                        matrix->device-vector
                        triplets->device-csr-matrix
                        vector*->device-array
                        vector*->device-matrix
                        vector->device-vector))

(define (phase-0-exports mod)
  (module-declared? mod #t)
  (define-values (variables syntax) (module->exports mod))
  (sort (for*/list ([exports (in-list (append variables syntax))]
                    [entry (in-list (match exports
                                      [(cons 0 entries) entries]
                                      [_ '()]))])
          (match-define (cons name _) entry)
          name)
        symbol<?))

(define unsafe-exports
  '((call-with-release resource call-with-release) (code->dtype dtype code->dtype)
                                                   (define-job)
                                                   (deposit)
                                                   (deposit->device-csr-matrix)
                                                   (deposit->list)
                                                   (deposit-release! deposit deposit-release!)
                                                   (deposit?)
                                                   (device-array-release! array release-array!)
                                                   (dtype->code dtype dtype->code)
                                                   (raft-abi-pointer)
                                                   (resources->handle-pointer)
                                                   (status-checker)
                                                   (with-array-views)
                                                   (with-deposits)
                                                   (with-release resource with-release)))

(define unsafe-names (sort (map car unsafe-exports) symbol<?))

(define (binding-of mod name)
  (define ns (make-base-empty-namespace))
  (parameterize ([current-namespace ns])
    (namespace-require mod)
    (match-define (list* source source-name _)
      (identifier-binding (namespace-symbol->identifier name)))
    (list (resolved-module-path-name (module-path-index-resolve source)) source-name)))

(define (private-module name)
  (collection-file-path (format "~a.rkt" name) "raft" "private"))

(test-case "R1: raft/unsafe's releases and dtype codes are raft's own bindings"
  (for ([row (in-list unsafe-exports)])
    (match row
      [(list public home private)
       (check-equal? (binding-of 'raft/unsafe public)
                     (list (private-module home) private)
                     (symbol->string public))]
      [(list _) (void)])))

(test-case "raft/core, raft/array, raft/compat, raft/unsafe and raft export exactly the documented names"
  (check-equal? (phase-0-exports 'raft/core) public-names)
  (check-equal? (phase-0-exports 'raft/array) array-names)
  (check-equal? (phase-0-exports 'raft/compat) compat-names)
  (check-equal? (phase-0-exports 'raft/unsafe) unsafe-names)
  (check-equal? (phase-0-exports 'raft) (sort (append public-names array-names) symbol<?)))

(test-case "raft does not load math-lib; raft/compat does"
  (define (loads-math? mod)
    (dynamic-require mod #f)
    (define source (current-namespace))
    (parameterize ([current-namespace (make-base-empty-namespace)])
      (namespace-attach-module source mod)
      (for/or ([math (in-list '(math math/array math/base math/flonum math/matrix))])
        (module-declared? math #f))))
  (check-false (loads-math? 'raft))
  (check-true (loads-math? 'raft/compat)))

(test-case "raft-version names the pinned RAFT release"
  (check-equal? (raft-version) "26.12.00"))

(test-case "raft-abi describes the headers the shim was compiled against"
  (define abi (raft-abi))
  (check-pred raft-abi? abi)
  (check-equal? (raft-abi-version abi) 2)
  (check-equal? (raft-abi-raft abi) (raft-version))
  (check-equal? (raft-abi-rmm abi) "26.12.00")
  (check-equal? (raft-abi-cccl abi) "3.6.0")
  (check-equal? (raft-abi-cuda-runtime abi) "13.2")
  (check-equal? (raft-abi-resource-types abi) 23)
  (check-pred exact-positive-integer? (raft-abi-handle-size abi)))

(test-case "raft-abi is the same value every time"
  (check-equal? (raft-abi) (raft-abi))
  (check-false (eq? (raft-abi) (raft-abi))))

(test-case "raft-abi prints its fields"
  (check-equal? (format "~a" (raft-abi))
                (format (string-append "#<raft-abi raft 26.12.00 rmm 26.12.00 cccl 3.6.0"
                                       " cuda-runtime 13.2 version 2 resource-types 23"
                                       " handle-size ~a>")
                        (raft-abi-handle-size (raft-abi))))
  (check-equal? (format "~s" (raft-abi)) (format "~a" (raft-abi))))

(test-case "struct-copy changes one field and equal? sees it"
  (define abi (raft-abi))
  (define other (struct-copy raft-abi abi [raft "26.10.00"]))
  (check-pred raft-abi? other)
  (check-equal? (raft-abi-raft other) "26.10.00")
  (check-equal? (raft-abi-rmm other) (raft-abi-rmm abi))
  (check-false (equal? other abi))
  (check-equal? (struct-copy raft-abi other [raft (raft-abi-raft abi)]) abi))

(test-case "the raft-abi pattern takes any subset of the fields by keyword"
  (match-define (raft-abi #:raft raft #:cccl cccl) (raft-abi))
  (check-equal? (list raft cccl) '("26.12.00" "3.6.0"))
  (match-define (raft-abi #:version version
                          #:raft _
                          #:rmm rmm
                          #:cccl _
                          #:cuda-runtime cuda-runtime
                          #:resource-types resource-types
                          #:handle-size handle-size)
    (raft-abi))
  (check-equal? (list version rmm cuda-runtime resource-types) '(2 "26.12.00" "13.2" 23))
  (check-equal? handle-size (raft-abi-handle-size (raft-abi)))
  (check-true (match (raft-abi)
                [(raft-abi) #t]))
  (check-equal? (match (struct-copy raft-abi (raft-abi) [raft "26.10.00"])
                  [(raft-abi #:raft "26.12.00") 'this-release]
                  [(raft-abi #:raft other) other])
                "26.10.00")
  (check-false (match 'not-a-tag
                 [(raft-abi) #t]
                 [_ #f])))

(test-case "raft-abi is a procedure in expression position"
  (check-equal? (map (lambda (query) (query)) (list raft-abi)) (list (raft-abi))))

(test-case "an unknown raft-abi field keyword is a syntax error naming the fields"
  (define namespace (make-base-namespace))
  (parameterize ([current-namespace namespace])
    (namespace-require 'racket/match)
    (namespace-require 'raft))
  (check-exn (lambda (e)
               (and (exn:fail:syntax? e)
                    (regexp-match? (string-append "^raft-abi: expected one of #:version #:raft #:rmm"
                                                  " #:cccl #:cuda-runtime #:resource-types"
                                                  " #:handle-size")
                                   (exn-message e))
                    (regexp-match? #rx"at: #:release" (exn-message e))))
             (lambda ()
               (parameterize ([current-namespace namespace])
                 (expand '(match (raft-abi)
                            [(raft-abi #:release r) r]))))))

(define (procedure-exports mod)
  (for*/list ([name (in-list (phase-0-exports mod))]
              [value (in-value (with-handlers ([exn:fail:syntax? (lambda (_) #f)])
                                 (dynamic-require mod name)))]
              #:when (procedure? value))
    (cons name value)))

(define (accepts? p keyword)
  (define-values (_required accepted) (procedure-keywords p))
  (and (memq keyword accepted) #t))

(define who-without-resources '(call-with-release))

(test-case "W1: an exported procedure that takes #:resources takes #:who, never required"
  (define takers
    (for*/list ([mod (in-list '(raft/array raft/compat raft/unsafe))]
                [export (in-list (procedure-exports mod))]
                #:when (or (accepts? (cdr export) '#:who) (accepts? (cdr export) '#:resources)))
      export))
  (for ([taker (in-list takers)])
    (match-define (cons name p) taker)
    (define-values (required _accepted) (procedure-keywords p))
    (check-true (implies (accepts? p '#:resources) (accepts? p '#:who)) (symbol->string name))
    (check-false (memq '#:who required) (symbol->string name)))
  (define (names-where keep?)
    (sort (remove-duplicates (filter-map (match-lambda
                                           [(cons name p) (and (keep? p) name)])
                                         takers))
          symbol<?))
  (check-equal? (names-where (lambda (p) (not (accepts? p '#:resources)))) who-without-resources)
  (check-equal? (names-where (lambda (p) (accepts? p '#:who)))
                '(array->device-array bytes->device-array
                                      bytes->device-vector
                                      call-with-release
                                      deposit
                                      device-matrix
                                      device-vector
                                      f32vector->device-vector
                                      f64vector->device-vector
                                      flvector->device-vector
                                      list*->device-array
                                      list*->device-csr-matrix
                                      list*->device-matrix
                                      list->device-vector
                                      matrix->device-matrix
                                      matrix->device-vector
                                      triplets->device-csr-matrix
                                      vector*->device-array
                                      vector*->device-matrix
                                      vector->device-vector)))
