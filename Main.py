import os 
import cv2
from cv2.gapi import threshold
import numpy as np 
import pytesseract
import re

'''
    Mapa de transformações morfologicas:
    E = erosão 
    D = Dilatação 
    O = abertura 
    C = fechamento
    B = Blackhat
'''

class Pipeline: 
    def __init__(self,path_to_images : str,morp_map,kernel): 
        #caminho para a images
        self.base_path = path_to_images
        self.images_path_list = self.get_image_list(path_to_images)
        if not self.images_path_list:
            return 
        
        #matriz das images originais 
        self.image_list = [] 
        self.image_list = self.open_images(self.images_path_list)
        if not self.image_list:
            return 
        
        self.prebinary = []
        self.prebinary = self.morphology_pipeline(self.image_list,"B",kernel)
        if not self.prebinary:
            return

        self.pre = self.pre_process(self.prebinary,self.images_path_list)
        if not self.pre:
            return 
        

        self.binary_images = []
        self.binary_images = self.limiarization(self.prebinary)
        if not self.binary_images:
            return 
        
        self.textos = []
        T_config =r'-l por --oem 3 --psm 6'
        for img in self.binary_images:
            text = pytesseract.image_to_string(img, lang="por",config=T_config)
            self.textos.append(text)



    def get_image_list(self,path_to_images : str):
        try: 
            return os.listdir(path_to_images)
        except FileNotFoundError:
            print("arquivos não encontrados")
            return 
    
    def open_images(self,images_names):
        loaded_images = []
        try:
            for image_name in images_names:
                fullpath = os.path.join(self.base_path,image_name)
                image = cv2.imread(fullpath,cv2.IMREAD_GRAYSCALE)#já salva em escala de cinza 
                if image is not None:
                    loaded_images.append(image)
                else:
                    print(f"Arquivo {fullpath} não encontrado ou corrompido")
            return loaded_images
        except FileNotFoundError:
            print("arquivo(s) não encontrados")
            return 
    
    def visualization(self,image_list):
        MAX_WIDTH = 800
        for i,image in enumerate(image_list):
            height,width = image.shape[:2]
            if width>MAX_WIDTH:
                scale_factor = MAX_WIDTH/width
                new_heigth = int(height * scale_factor)
                new_image = cv2.resize(image,(MAX_WIDTH,new_heigth),interpolation=cv2.INTER_LINEAR)
            else:
                new_image = image 

            cv2.imshow(f"Imagem{i}",new_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
      
    def pre_process(self,image_list,images_path_list):
        pro_images = []
        CONTRAST_LIMIT = 1.5
        #CLAHE (Contrast Limited Adaptive Histogram Equalization).
        #calcula o contraste local durante a equalização 
        clahe = cv2.createCLAHE(clipLimit=CONTRAST_LIMIT,tileGridSize=(5,5))
        try:
            for i,image in enumerate(image_list):
                #fullpath = os.path.join(self.pro_path,self.images_path_list[i]) 
                processed_image = clahe.apply(image)
                if processed_image is not None:
                    pro_images.append(processed_image)
                else:
                    print(f"Não foi possivel pre-processar a imagem - {images_path_list[i]}")
            
            return pro_images

        except Exception as e:
            print(f"Erro durante o pre-processamento:{e}")

    def limiarization(self,images):
        binary_images = [] 
        try:
            for image in images:
                _,bin_image = cv2.threshold(image,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
                #bin_image = cv2.adaptiveThreshold(image,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,21,5)
                if bin_image is not None:
                    binary_images.append(bin_image)
                else:
                    print("Erro em bin_image")
                
            return binary_images
        except Exception as e:
            print(f"Erro ao limiarizar as imagens - {e}")
            return
    
    def morphology_pipeline(self,imagens,morp_map : str,kernel):
        morph_images = []
        try:
            for image in imagens:
                for op in morp_map:
                    if op.upper() == "E":
                        image = cv2.erode(image,kernel,iterations=1)
                    elif op.upper() == "D":
                        image = cv2.dilate(image,kernel,iterations=1)
                    elif op.upper() == "O":
                        image = cv2.morphologyEx(image, cv2.MORPH_OPEN,kernel)
                    elif op.upper() == "C":
                        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE,kernel)
                    elif op.upper() == "B":
                        image = cv2.morphologyEx(image,cv2.MORPH_BLACKHAT,kernel)
                    else:
                        print("erro no mapa,nehuma operação passada")
                if image is not None:
                    morph_images.append(image)
                else:
                    print("imagem None")
            return morph_images

        except Exception as e:
            print("erro ao aplicar transformações morfologicas")

if __name__ == "__main__":
    path = "Imagens/Textos"
    pre_processed_path = "Imagens/processadas"

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
    map = "" 
    data = Pipeline(path,map,kernel)
    #data.visualization(data.binary_images)

 
