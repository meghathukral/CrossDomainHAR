from enum import Enum


class EncoderType(str, Enum):

    CONVOLUTION = "CONV"
    RECURRENT = "REC"
    CONVRECURRENT = "CONVREC"
    CPCENC = "CPCENC"
    CPCSIM = "CPCSIMTEACHER"


class OptimizerType(str, Enum):

    SGD = "SGD"
    ADAM = "ADAM"


class ProcessType(str, Enum):

    PSEUDOLABELGEN = "PSEUDOLABELGEN"
    ADAM = "ADAM"


class PseudolabelGenMethodType(str, Enum):

    KMEANS = "KMEANS"
    SUPERVMODEL = "SUPERVMODEL"
    UNSUPERVMODEL = "UNSUPERVMODEL"
