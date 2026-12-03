"""Create wordle_query.cpp: Selby's solver with a batch query mode (-Q).

The original wordle.cpp is left untouched. The patch adds a -Q option; when it is
given, the program reads game-state queries from stdin (one per line, in the
solver's -w syntax) and answers each with the solver's exact search, reusing the
solver's cache across queries. This avoids the ~0.7 s start-up cost per query.
"""
import sys

src_path, dst_path = sys.argv[1], sys.argv[2]
src = open(src_path).read()


def replace_once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"patch failed: expected 1 occurrence, found {count}:\n{old}")
    return text.replace(old, new)


# 1. Accept a -Q flag.
src = replace_once(
    src,
    '"a:A:b:c:C:deHh:j:r:R:n:N:g:l:L:p:S:st:M:TUw:x:z:"',
    '"a:A:b:c:C:deHh:j:r:R:n:N:g:l:L:p:S:st:M:TUw:x:z:Q"',
)
src = replace_once(
    src,
    "    case 'z': prl=atoi(optarg);break;\n",
    "    case 'z': prl=atoi(optarg);break;\n    case 'Q': querymode=1;break;\n",
)

# 2. Declare the flag next to the other option variables.
src = replace_once(
    src,
    "  const char*treefn=0,*treestyle=0,*analyse=0,*toplist=0,*joblist=0,*topword=0;",
    "  const char*treefn=0,*treestyle=0,*analyse=0,*toplist=0,*joblist=0,*topword=0;\n"
    "  int querymode=0;",
)

# 2b. Bug fix for query mode: when the top-level word list is a single given word,
# minoverwords_givenlist() stores Q(s, word) in the cache as if it were the optimum
# V(s) for this set of possible answers. Harmless in the original program (only
# used for first words), but in query mode it corrupts later queries. Suppress
# top-level cache writes while answering a "state.word" query.
src = replace_once(
    src,
    "int minoverwords_givenlist(list&trywordlist,const char*joblist,list&oktestwords,list&hwsubset,int depth,int toplevel,int lowerbound,int beta,int *rbest){",
    "int noqcache=0;\n"
    "int minoverwords_givenlist(list&trywordlist,const char*joblist,list&oktestwords,list&hwsubset,int depth,int toplevel,int lowerbound,int beta,int *rbest){",
)
src = replace_once(
    src,
    "  if(exact)writeoptcache(depth,oktestwords,hwsubset,mi);\n  if(!exact)writelboundcache(depth,oktestwords,hwsubset,mi);",
    "  if(!(toplevel&&noqcache)){\n"
    "    if(exact)writeoptcache(depth,oktestwords,hwsubset,mi);\n"
    "    if(!exact)writelboundcache(depth,oktestwords,hwsubset,mi);\n"
    "  }",
)

# 3. After initialisation, run the query loop instead of the normal search.
src = replace_once(
    src,
    "  double cpu0=cpu();\n  int i,o,nh;\n",
    """  double cpu0=cpu();
  int i,o,nh;
  if(querymode){
    char line[4096];
    while(fgets(line,sizeof(line),stdin)){
      size_t L=strlen(line);
      while(L>0&&(line[L-1]=='\\n'||line[L-1]=='\\r'||line[L-1]==' '))line[--L]=0;
      if(L==0)continue;
      int best=-1,parts=1;
      for(size_t c=0;c<L;c++)if(line[c]=='.')parts++;
      noqcache=(parts%2==1);   // odd number of fields = query ends with a guess word
      state st;
      int val=minoverwords_toplevel(0,0,line,infinity,&best,&st);
      noqcache=0;
      printf("RESULT\\t%s\\t%d\\t%s\\t%lu\\n",line,val,
             best>=0?testwords[best].c_str():"-",(unsigned long)st.hwsubset.size());
      fflush(stdout);
    }
    return 0;
  }
""",
)

open(dst_path, "w").write(src)
print(f"wrote {dst_path}")
