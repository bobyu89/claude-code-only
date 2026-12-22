# dolphin emblem drawn from a cubic outline
import numpy as np, cv2, sys
from scipy.interpolate import splprep, splev
P=np.array([(.10,.60),(.17,.53),(.24,.47),(.36,.36),(.46,.31),(.50,.20),(.60,.17),(.58,.29),(.70,.36),(.80,.50),(.85,.66),(.95,.70),(.98,.80),(.86,.77),(.80,.90),(.74,.84),(.77,.70),(.70,.58),(.58,.52),(.50,.54),(.46,.68),(.37,.70),(.40,.57),(.28,.60),(.17,.62)])
t,_=splprep(np.vstack([P,P[:1]]).T,s=0,per=1,k=2); x,y=splev(np.linspace(0,1,600),t)
im=np.zeros((1024,1024),np.uint8); cv2.fillPoly(im,[np.int32(np.stack([x,y],1)*1024*[.72,.72]+[.14*1024,.15*1024])],255)
cv2.circle(im,(512,512),490,255,22); cv2.circle(im,(300,545),9,0,-1)
cv2.imwrite(sys.argv[1],im)
