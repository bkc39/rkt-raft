#hasheq((atomic-upload
         .
         (module program racket/base
           (require ffi/unsafe/atomic
                    raft/compat)
           (define bs (make-bytes (* 9 1024 1024) 7))
           (define v
             (call-as-atomic (lambda () (bytes->device-vector bs #:dtype 'float32))))
           (write (equal? (device-vector->bytes v) bs))))
        (atomic-download
         .
         (module program racket/base
           (require ffi/unsafe/atomic
                    raft/compat)
           (define bs (make-bytes (* 9 1024 1024) 7))
           (define v (bytes->device-vector bs #:dtype 'float32))
           (write (equal? (call-as-atomic (lambda () (device-vector->bytes v))) bs)))))
