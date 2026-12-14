"""Learned Q9 residual logits from sparse, causal role bindings.

An actor register is keyed by observed character IDs. The cast variant
retrieves associated partners and objects. Dialog distinguishes quoted words
and addressees, conditioning each correction on a speaker hypothesis.
"""
from pathlib import Path
import hashlib
import os
import struct
import torch
from torch import nn
import torch.nn.functional as F

VARIANTS = ["cast", "dialog"]
RING = 320
CLASSES = 16
STATES = 8

# The dictionary is used to compile token tags. No text corpus is needed.
DECODER_HASH = "c03217256d53f2277ebc98c7dc79d3e46330e7a5342e106a0466b1ea03a4a524"
(OTHER, CONTENT, NAME, PERSON, PRONOUN, SPEECH, ARTICLE, LINK, TRANSFER,
 DESCRIPTOR, STOP, QUOTE, ACTION, FIRST, POSSESSIVE, SUFFIX) = range(CLASSES)
# Eight query types crossing two modes (in quoted speech or narration).
DIALOG_CUE = (0,0,1,1,2,3,4,5,5,4,6,7,0,2,4,0)


def _tag(raw):
    word = raw.decode("utf8", "ignore")
    s = word.strip()
    w = s.lower()
    if any(ch in s for ch in '"“”'):
        return QUOTE
    if "\n" in word or s in {".","!","?",",",":"}:
        return STOP
    if not s or not s[0].isascii() or not s[0].isalpha():
        return OTHER
    if not word.startswith(" ") and s[0].islower():
        return SUFFIX
    if w in {"a","an","the","another","some","this","that"}:
        return ARTICLE
    if w in {"his","her","their","my","your","our","its"}:
        return POSSESSIVE
    if w in {"he","she","they","it","him","them"}:
        return PRONOUN
    if w in {"i","you","me","we","us"}:
        return FIRST
    if w in {"and","or","to","with","from","named","called","met","together"}:
        return LINK
    if w in {"said","says","say","asked","asks","ask","replied","told","tell",
             "cried","shouted","wanted","thought","thank","sorry","hello","hi"}:
        return SPEECH
    if w in {"had","has","have","got","took","gave","give","shared","share","showed",
             "found","held","picked","bought","lost","loved","liked","grabbed","made"}:
        return TRANSFER
    if w in {"boy","girl","mom","mommy","dad","daddy","father","mother","brother",
             "sister","man","woman","lady","baby","friend","cat","dog","bird","bunny",
             "bear","mouse","lion","puppy","rabbit","king","fox","frog","duck","horse"}:
        return PERSON
    if w in {"red","blue","green","orange","yellow","brown","purple","white","black",
             "pink","little","tiny","very","big","small","pretty","favorite","new",
             "old","nice","kind","beautiful","special","soft","happy","good","magic"}:
        return DESCRIPTOR
    if w in {"was","is","were","are","be","am","can","will","would","could","play",
             "went","did","saw","looked","felt","helped","help","ran","walked","came"}:
        return ACTION
    if w in {"once","one","then","when","but","as","after","now","no","yes","why",
             "in","on","at","so","what","how","if","every","there","upon","of","for",
             "everyone","do","can","thank","from","just","only","soon","suddenly",
             "all","not","by","up","down","too","again","ok","let","finally","while",
             "maybe","look","th","wh","oh","okay","wow","please","where","out"}:
        return OTHER
    return NAME if s[0].isupper() else CONTENT


def tags(vocab):
    if os.environ.get("NF_ROLE_DECODER"):
        choices = [Path(os.environ["NF_ROLE_DECODER"])]
    else:
        choices = [Path(__file__).resolve().parents[1]/"results/overnight/v2048/decoder.bin",
                   Path("data/decoder.bin"), Path("full/decoder.bin")]
    path = next((p for p in choices if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Need v2048 decoder.bin to assign roles. Set NF_ROLE_DECODER.")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DECODER_HASH:
        raise ValueError("Wrong role token dictionary")
    offsets = struct.unpack_from("<2049H",raw)
    data = raw[4098:]
    types = [_tag(data[i:j]) for i,j in zip(offsets,offsets[1:])]
    return torch.tensor(types[:vocab],dtype=torch.long)


def cost(cfg, variant):
    if variant not in VARIANTS or not 0 < cfg.vocab <= 2048 or cfg.vocab%2:
        raise ValueError("Unsupported role variant or vocabulary")
    if not 0 < cfg.context < RING:
        raise ValueError("Need a shorter attention context than the event ring")
    return dict(rom_bytes=16 + 2*cfg.vocab + CLASSES*CLASSES*STATES,
                sram_bytes=RING*4 + cfg.vocab//2 + 384,
                cycles=1024 + 12*RING + 10*cfg.vocab + 32*10,
                assumptions="320 packed actor bindings, nibble scratch, 128-byte staged cue table. "
                            "Serial x32 token pairs with ten-clock ROM service and Q9 in-place "
                            "readout. Excludes common token decoder and sampling.")


def _quantize(x,q,scale):
    hard = (x.detach()*scale).round().clamp(-128,127)/scale
    if q==1:
        return hard + (x-x.detach())
    return x + q*(hard-x.detach())


@torch.no_grad()
def _events(ids, classes, cue_table, vocab, context, dialog):
    b,t = ids.shape
    tags_at = classes[ids]
    bos = ids==0
    pos = torch.arange(t,device=ids.device)
    beginnings = torch.where(bos,pos,0).cummax(1).values
    person = (tags_at==NAME) | (tags_at==PERSON)
    prev = F.pad(tags_at[:,:-1],(1,0))
    if dialog:
        flips = (tags_at==QUOTE).cumsum(1)
        spoken = ((flips - F.pad(flips[:,:-1],(1,0)).gather(1,beginnings)) & 1).bool()
        subject = person & ~spoken
        mode = cue_table[tags_at] + spoken.long()*8
    else:
        subject = person
        mode = tags_at
    # Positions are shifted by one to reserve a sentinel for an empty register.
    recent = torch.where(subject,pos+1,0).cummax(1).values
    actor = F.pad(ids,(1,0)).gather(1,recent).masked_fill(recent<=beginnings,0)
    if dialog:
        # Quoted tokens point back to the last character in narration.
        owner = actor
        rel = spoken.short() * (5 + 2*person.short())
    else:
        # Bind each observed object and partner to the *previous* actor.
        owner = F.pad(actor[:,:-1],(1,0))
        obj = ((tags_at==CONTENT) | (tags_at==PERSON) | (tags_at==DESCRIPTOR))
        cue = ((prev==ARTICLE) | (prev==DESCRIPTOR) | (prev==TRANSFER) | (prev==POSSESSIVE))
        partner = person & (prev==LINK)
        related = obj | person | (tags_at==ACTION)
        rel = torch.where(partner,7,torch.where(obj & cue,6,4*related.short()))
    age = pos[:,None] - pos[None,:] + 1
    valid = ((age>0) & (age<=RING) & (pos[None,None,:]>=beginnings[:,:,None]) & ~bos[:,None,:])
    level = 1 + (age<=context).short() + (age<=24)
    if dialog:
        level = torch.maximum(level, 4*spoken[:,None,:].short())
    matched = (actor[:,:,None]==owner[:,None,:]) & (actor[:,:,None]!=0)
    level = torch.maximum(level, matched*rel[:,None,:])
    self_ref = (actor[:,:,None]==ids[:,None,:]) & (actor[:,:,None]!=0)
    level = torch.maximum(level,(6 if dialog else 5)*self_ref.short())
    state = torch.zeros((b,t,vocab),device=ids.device,dtype=torch.int32)
    state.scatter_reduce_(2,ids[:,None,:].expand(b,t,t),(level*valid).int(),reduce="amax")
    # Low three bits select the role. High bits select the current cue.
    state.add_((mode*STATES).unsqueeze(-1).int())
    return state.long()


class Branch(nn.Module):
    def __init__(self, cfg, variant):
        super().__init__()
        cost(cfg,variant)
        self.vocab = cfg.vocab
        self.context = cfg.context
        self.variant = variant
        self.q = 1.
        self.register_buffer("classes",tags(cfg.vocab))
        self.register_buffer("dialog_cues",torch.tensor(DIALOG_CUE,dtype=torch.long))
        self.bias = nn.Parameter(torch.zeros(cfg.vocab))
        self.lookup = nn.Parameter(torch.zeros(CLASSES*STATES, CLASSES))

    def events(self, ids):
        return _events(ids,self.classes,self.dialog_cues,self.vocab,self.context,self.variant=="dialog")

    def forward(self, ids):
        index = self.events(ids)
        table = _quantize(self.lookup,self.q,32)
        values = table.index_select(1,self.classes) + _quantize(self.bias,self.q,64)
        return torch.gather(values,0,index.flatten(0,1)).reshape_as(index)

    def pack(self):
        return pack(self)


@torch.no_grad()
def pack(model):
    if model.q!=1 or not all(torch.isfinite(x).all() for x in model.parameters()):
        raise ValueError("Expected hardened finite role model")
    raw = bytearray(struct.pack("<4s6H",b"ROL1",VARIANTS.index(model.variant),
                                model.vocab,RING,model.context,CLASSES,9))
    labels = model.classes.cpu() | (model.dialog_cues[model.classes].cpu()<<4)
    biases = (model.bias.float().cpu()*64).round().clamp(-128,127).long() & 255
    raw.extend(torch.stack((labels,biases),dim=1).byte().numpy().tobytes())
    table = (model.lookup.float().cpu()*32).round().clamp(-128,127).to(torch.int8)
    raw.extend(table.numpy().tobytes())
    if len(raw)!=cost(model,model.variant)["rom_bytes"]:
        raise ValueError("Mismatched role ROM")
    return bytes(raw)
