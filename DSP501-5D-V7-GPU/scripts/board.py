import sys, types
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'runtime/board'))
sys.modules['tensorboard.compat.notf']=types.ModuleType('tensorboard.compat.notf')
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
if __name__=='__main__':
    from tensorboard import program
    tb=program.TensorBoard()
    tb.configure(argv=[None,'--host','127.0.0.1','--port','6006','--logdir',str(base/'full/events'),'--reload_interval','5'])
    sys.exit(tb.main())
