"""Derive compact device kernels from the SHA-locked local PTX. No runtime JIT compiler package needed."""
from rules import LAB,sha,check


def sub(src,a,b,n=1):
    check(src.count(a)==n,'source drift '+a)
    return src.replace(a,b)


def generate(path):
    orig=LAB/'fo10-stream-04/group.ptx'
    check(sha(orig)=='619c510c031cb1164d9cfa653dfb0ec6d25075a025ae93ecf5618fc83e2e94ae','ptx pin')
    code=orig.read_text()
    for a,b in [
        ('inverse)','inverse, .param .u64 mapper, .param .u32 split)'),
        ('.reg .pred %illegal;','''.reg .pred %illegal,%short;
 .reg .b16 %bits;
 .reg .u32 %base,%ti,%cut,%addr;
 .reg .u64 %mp,%tmp;'''),
        ('and.b32 %pitch,%packed,65535;', '''ld.param.u64 %mp,[mapper];
 mul.wide.u32 %tmp,%packed,8;
 add.u64 %mp,%mp,%tmp;
 ld.global.u32 %base,[%mp];
 ld.global.u32 %packed,[%mp+4];
 and.b32 %pitch,%packed,65535;''')]:
        code=sub(code,a,b,3)
    for a,b in [
        ('add.u32 %r10,%r8,%live;', 'mad.lo.u32 %r10,%r8,%pitch,%base; add.u32 %r10,%r10,%live;'),
        ('ld.global.u32 %start,[%d4+12];','mov.u32 %start,%base;'),
        ('mov.u32 %packed,%r9;','sub.u32 %packed,%r9,1;'),
        ('ld.global.u32 %start,[%ptr+4];','mov.u32 %start,%base;'),
        ('add.u32 %r15,%r13,%live;', 'mad.lo.u32 %r15,%r10,%pitch,%base; add.u32 %r15,%r15,%live;'),
        ('add.u32 %r11,%r9,%live;','add.u32 %r11,%base,%live;'),
        ('.param .f32 round_weight','.param .u64 round_counter'),
        ('ld.param.f32 %f0,[round_weight];','''ld.param.u64 %mp,[round_counter];
 ld.global.u32 %ti,[%mp]; cvt.rn.f32.u32 %f0,%ti;''')]:
        code=sub(code,a,b)
    # split=0 also works for FP32. Index maps are per turn and per seat.
    def read(idx,ptr,f):
        return f'''ld.param.u32 %cut,[split];
 setp.lt.u32 %short,{idx},%cut;
 min.u32 %addr,{idx},%cut;
 mul.wide.u32 %tmp,%addr,2;
 sub.u64 %mp,{ptr},%tmp;
 @%short ld.global.u16 %bits,[%mp];
 @%short cvt.f32.f16 {f},%bits;
 @!%short ld.global.f32 {f},[%mp];'''
    code=sub(code,'ld.global.f32 %f6,[%d18];',read('%r16','%d18','%f6'))
    code=sub(code,'st.global.f32 [%d18],%f11;', '''@%short cvt.rn.f16.f32 %bits,%f11;
 @%short st.global.u16 [%mp],%bits;
 @!%short st.global.f32 [%mp],%f11;''')
    ev=code[code.index('.visible'):code.index('.visible .entry update')]
    ev=ev.replace('.entry ','.entry avg_')
    ev=sub(ev,'ld.global.f32 %f1, [%d8];',read('%r10','%d8','%f1'))
    ev=sub(ev,'ld.global.f32 %one_action,[%ptr];',read('%idx','%ptr','%one_action'),2)
    ev=sub(ev,'ld.global.f32 %f4, [%d13];',read('%r15','%d13','%f4'))
    path.write_text(code+ev,encoding='ascii',newline='\n')
