"""Synchronous transport. The stop controller receives predictions only."""
import copy,random
import model_ops as ops
import torch,torch._dynamo,numpy as np
def neural(job,a,observe,params):
    kind=job['model'];seed=job['seed'];cfg=job['config'];stop=job['early_stop'];epochs=100 if stop else job['epochs']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=ops.Neural(kind,a['train_x'].shape[2],a['train_x'].shape[1]);xx=torch.tensor(a['train_x'],dtype=torch.float32);yy=torch.tensor(a['train_y'],dtype=torch.float32)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],betas=(.9,.999),eps=1e-8,weight_decay=cfg['weight_decay'],amsgrad=False,foreach=False,fused=False)
    gen=torch.Generator().manual_seed(seed)
    epoch=0;done=False;state=None
    def finish_epoch(k):
        nonlocal state
        if not stop:return False
        pred=ops.predict(model,a['stop_x'])*params['ys']+params['ym']
        improved,done=observe(k,pred)
        if improved:state=copy.deepcopy(model.state_dict())
        return done
    while epoch<epochs and not done:
        model.train();order=torch.randperm(len(yy),generator=gen)
        for start in range(0,len(yy),64):
            ix=order[start:start+64];opt.zero_grad();loss=((model(xx[ix])-yy[ix])**2).mean()
            if not torch.isfinite(loss):raise ValueError('NONFINITE_TRAIN_LOSS')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if not all(torch.isfinite(p).all() for p in model.parameters()):raise ValueError('NONFINITE_PARAMETERS')
        epoch+=1;done=finish_epoch(epoch)

    if stop:
        assert state is not None
        model.load_state_dict(state)
    return model,epoch

def fit(job,a,observe,params):
    assert set(a)=={'train_x','train_y','stop_x','score_x','score_ids'}
    assert len(a['train_x'])==len(a['train_y']) and all(np.isfinite(a[k]).all() for k in a)
    assert a['train_x'].ndim==3 and a['train_x'].shape[1]==job['W']
    if job['model'] in ['MLP','LSTM']:model,epoch=neural(job,a,observe,params)
    else:
        model=ops.sklearn_factory(job['model'],job['seed']);model.set_params(**job['config']);model.fit(a['train_x'].reshape(len(a['train_x']),-1),a['train_y']);epoch=0
    pred=ops.predict(model,a['score_x'])*params['ys']+params['ym'] if len(a['score_x']) else np.array([],dtype=float)
    return model,epoch,pred
