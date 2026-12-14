from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from mmengine.hooks import CheckpointHook

@HOOKS.register_module()
class SplitTrainingHook_RDB(Hook):

    # this hook must run before the CheckpointHook to ensure optimizer and param_scheduler are saved!
    priority = 'NORMAL'
    def __init__(self, stop_after_epoch):
        self.stop_after_epoch = stop_after_epoch

    def after_train_epoch(self, runner):

        # Stop training after 'stop_after_epoch' epochs have been completed
        # runner.epoch is 0-based, epoch will be incremented after this hook
        if self.stop_after_epoch == runner.epoch + 1:

            # ensure optimizer and param_scheduler are saved so we can resume from here!
            for hook in runner._hooks:
                if isinstance(hook, CheckpointHook):
                    hook.save_optimizer = True
                    hook.save_param_scheduler = True

            runner.train_loop.stop_training = True
