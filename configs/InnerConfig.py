visualizer=dict(type='Visualizer',
                vis_backends=[dict(type='MLflowVisBackend',
                                   tracking_uri='http://127.0.0.1:5000/',
                                   exp_name='test-zj-3',
                                   run_name='mmengine-test1',
                                   tags={'description': 'test mmengine'},
                                   artifact_suffix=('.json', '.log', '.py',
                                         '.yaml', '.yml', '.pth', '.pt', 'last_checkpoint')
                                   )
                              ]
                )

signal_handler_hook=dict(type='SignalHandlerHook', priority="ABOVE_NORMAL")
signal_imports="signalHandlerHook"
allow_failed_imports=False