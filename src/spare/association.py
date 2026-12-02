"""Original frozen synthetic association generator; no model execution."""
from dataclasses import dataclass
import random,re,hashlib
TEMPLATES=('colon','arrow','choice')

def word_pool(tokenizer):
    pool = []
    for idx in range(5000, tokenizer.vocab_size):
        piece = tokenizer.convert_ids_to_tokens(idx)
        if re.fullmatch(r'▁[a-z]{5,7}', piece):
            word = piece[1:]
            if tokenizer.encode(' ' + word, add_special_tokens=False) == [idx]:
                pool.append((word, idx))
    assert len(pool) >= 500
    return pool

@dataclass
class Example:
    prompt: str
    gold: int
    candidates: list[int]
    labels: list[str]
    target_pos: int
    token_length: int
    target_distance: int
    answer_index: int
    seed: int
    n: int
    template: str

def make_example(tokenizer, pool, n: int, seed: int, template: str):
    assert template in TEMPLATES
    rng = random.Random(seed * 7919 + n * 131 + TEMPLATES.index(template))
    chosen = rng.sample(pool, 2 * n)
    keys, vals = chosen[:n], chosen[n:]
    facts = list(zip(keys, vals))
    rng.shuffle(facts)
    # Earliest quarter balances target locations across seeds and ensures a
    # useful distance for N >= 64 relative to 24 layers * (conv_size-1)=72.
    target = rng.randrange(max(1, n // 4))
    key, val = facts[target]
    distractors = rng.sample([x for x in vals if x != val], 3)
    options = [val] + distractors
    rng.shuffle(options)
    correct = options.index(val)
    if template == 'colon':
        lines = [f'{a[0]}: {b[0]}\n' for a,b in facts]
        suffix = f'{key[0]}:'
        candidate_ids = [x[1] for x in options]
        labels = [x[0] for x in options]
    elif template == 'arrow':
        lines = [f'{a[0]} -> {b[0]}\n' for a,b in facts]
        suffix = f'{key[0]} ->'
        candidate_ids = [x[1] for x in options]
        labels = [x[0] for x in options]
    else:
        lines = [f'{a[0]} is {b[0]}.\n' for a,b in facts]
        suffix = (f'What is paired with {key[0]}? '
                  + ' '.join(f'{letter}) {value[0]}' for letter,value in zip('ABCD',options))
                  + '\nAnswer:')
        candidate_ids = [tokenizer.encode(' '+letter, add_special_tokens=False)[0] for letter in 'ABCD']
        assert all(len(tokenizer.encode(' '+letter, add_special_tokens=False)) == 1 for letter in 'ABCD')
        labels = list('ABCD')
    prefix = ''.join(lines)
    prompt = prefix + suffix
    token_length = len(tokenizer.encode(prompt))
    target_pos = len(tokenizer.encode(''.join(lines[:target])))
    target_end = len(tokenizer.encode(''.join(lines[:target+1])))
    assert len({a[0] for a,b in facts}) == n
    assert len({b[0] for a,b in facts}) == n
    assert token_length <= 2048
    assert len(set(candidate_ids)) == 4
    return Example(prompt, correct, candidate_ids, labels, target_pos,
                   token_length, token_length-target_end, correct, seed, n, template)
def record(tok,pool,n,seed):
    ex=make_example(tok,pool,n,seed,'colon')
    facts,query=ex.prompt.rsplit('\n',1)
    prefix=facts+'\n';pre=tok.encode(prefix);ids=tok.encode(ex.prompt)
    assert len(ids)==ex.token_length<=2048 and ids[:len(pre)]==pre
    assert 1<=len(ids)-len(pre)<=8 and facts.count('\n')+1==n
    for cid,label in zip(ex.candidates,ex.labels):
        continued=tok.encode(ex.prompt+' '+label)
        assert continued[:len(ids)]==ids and continued[len(ids)]==cid
    return {'prompt_id':f'colon_N{n}_s{seed}','seed':seed,'n':n,'template':'colon',
            'prompt':ex.prompt,'prompt_sha256':hashlib.sha256(ex.prompt.encode()).hexdigest(),
            'tokens':ex.token_length,'target_pos':ex.target_pos,'target_distance':ex.target_distance,
            'candidate_ids':ex.candidates,'candidate_labels':ex.labels,'gold_index':ex.gold,
            'gold_label':ex.labels[ex.gold],'query_boundary_token_index':len(pre),
            'prefix_tokens':len(pre),'suffix_tokens':len(ids)-len(pre),'query_text':query,
            'association_prefix_sha256':hashlib.sha256(prefix.encode()).hexdigest()}
