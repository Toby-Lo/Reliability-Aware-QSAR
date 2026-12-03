Sample input file for GB and PB calculation
&general
startframe=1501, endframe=20000, interval=2, ligand_mask=:224, receptor_mask=:1-223, keep_files=1, netcdf=1, verbose=2,
/
&gb
igb=8, saltcon=0.150,
/
&pb
inp=1, istrng=0.15, radiopt=0,
/
