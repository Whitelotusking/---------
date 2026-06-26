from collections import Counter
from hackatari.core import HackAtari

def obj_row(i, obj):
    if obj is None:
        return (i, None, None, None, None, None, None)
    return (
        i,
        getattr(obj, 'category', type(obj).__name__),
        getattr(obj, 'xy', None),
        getattr(obj, 'wh', None),
        getattr(obj, 'center', None),
        getattr(obj, 'rgb', None),
        getattr(obj, 'orientation', None),
    )

for env_name in ['ALE/Qbert-v5', 'QbertNoFrameskip-v4', 'Qbert-v4']:
    print('\n===== ENV', env_name, '=====')
    env = HackAtari(env_name=env_name, mode='ram', obs_mode='ori', render_mode='rgb_array')
    obs, info = env.reset(seed=0)
    print('action_meanings', env._env.unwrapped.get_action_meanings())
    for t in range(12):
        cats = Counter(getattr(o, 'category', None) for o in env.objects if o is not None)
        print(f'-- t={t} cats={dict(cats)}')
        for row in [obj_row(i,o) for i,o in enumerate(env.objects) if o is not None][:40]:
            print(row)
        # rotate through legal primitive moves to make objects appear/change
        action = [0,1,2,3,4,5][t % 6]
        obs, reward, term, trunc, info = env.step(action)
        print('step action', action, 'reward', reward, 'term', term, 'trunc', trunc)
        if term or trunc:
            obs, info = env.reset(seed=0)
    env.close()
