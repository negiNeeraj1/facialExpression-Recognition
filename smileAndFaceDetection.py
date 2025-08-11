import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier('haarcascade_smile.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')

cap=cv2.VideoCapture(0)
while True:
     _,img = cap.read()
     gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
     faces = face_cascade.detectMultiScale(gray,1.1,5)
     for (x,y,w,h) in faces:
          cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
          roi_gray = gray[y:y+h,x:x+w]
          roi_color = img[y:y+h,x:x+w]
          smile = smile_cascade.detectMultiScale(roi_gray,1.8,20)
          eyes = eye_cascade.detectMultiScale(roi_gray,1.3,6)
          for (sx,sy,sw,sh) in smile:
               cv2.rectangle(roi_color,(sx,sy),(sx+sw,sy+sh),(0,255,0),2)
          for (ex,ey,ew,eh) in eyes:
               cv2.rectangle(roi_color,(ex,ey),(ex+ew,ey+eh),(0,255,0),2)
          # Simple emotion heuristics using Haar results
          emotion = "Neutral"
          emoji = ":|"
          # Happy if a wide smile relative to face width is detected
          is_happy = False
          for (sx, sy, sw, sh) in smile:
               if sw / float(w) >= 0.35:
                    is_happy = True
                    break
          if is_happy:
               emotion = "Smiling"
               emoji = ":)"
          else:
               # Angry if eyes look squinted (small height vs width)
               squint_scores = []
               for (ex, ey, ew, eh) in eyes:
                    if ew > 0:
                         squint_scores.append(1.0 - (eh / float(ew)))
               if len(squint_scores) > 0 and max(squint_scores) >= 0.55:
                    emotion = "Angry"
                    emoji = ">:("
               elif len(eyes) == 0 and len(smile) == 0:
                    # If neither eyes nor smile are confidently found, label as Sad
                    emotion = "Sad"
                    emoji = ":("
          # Put text label just above the face box
          text_y = y - 10 if y - 10 > 20 else y + 20
          cv2.putText(img, f"{emotion} {emoji}", (x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
     cv2.imshow('img',img)
     if cv2.waitKey(1) & 0xFF == ord('q'):
          break
cap.release()
cv2.destroyAllWindows()
