((raft-version) (values "\"26.12.00\"\n") "" "")
((match-define
  (raft-abi #:raft raft #:rmm rmm #:cccl cccl #:cuda-runtime cuda-runtime)
  (raft-abi))
 (values "")
 ""
 "")
((printf
  "raft ~a\nrmm ~a\ncccl ~a\ncuda-runtime ~a\n"
  raft
  rmm
  cccl
  cuda-runtime)
 (values "")
 "raft 26.12.00\nrmm 26.12.00\ncccl 3.6.0\ncuda-runtime 13.2\n"
 "")
((device-count) (values "1\n") "" "")
