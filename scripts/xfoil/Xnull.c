/* Порожній драйвер X11 для plotlib: XFOIL працює без вікна (у скрипті PLOP / G F). */
void gwxrevflag_(int *r){*r=0;}
void gwxopen_(int *x,int *y,int *d){*x=1024;*y=768;*d=24;}
void gwxwinopen_(int *a,int *b,int *c,int *d){}
void gwxclear_(void){}
void gwxstatus_(int *a,int *b,int *c,int *d){*a=0;*b=0;*c=1024;*d=768;}
void gwxclose_(void){}
void gwxdestroy_(void){}
void gwxflush_(void){}
void gwxdisplaybuffer_(void){}
void gwxdrawtobuffer_(void){}
void gwxdrawtowindow_(void){}
void gwxline_(int *a,int *b,int *c,int *d){}
void gwxresize_(int *a,int *b){}
void gwxlinez_(int *a,int *b,int *n){}
void gwxpoly_(int *a,int *b,int *n){}
void gwxsetcolor_(int *p){}
void gwxsetbgcolor_(int *p){}
void gwxcolorname2rgb_(int *r,int *g,int *b,int *n,char *s){*r=*g=*b=0;}
void gwxallocrgbcolor_(int *r,int *g,int *b,int *ic){*ic=0;}
void gwxfreecolor_(int *p){}
void gwxstring_(int *x,int *y,char *s,int *n){}
void gwxdash_(int *m){}
void gwxreset_(void){}
void gwxpen_(int *p){}
void gwxcurs_(int *x,int *y,int *s){*x=0;*y=0;*s=0;}
void gwxcursc_(int *x,int *y,int *b){*x=0;*y=0;*b=0;}
