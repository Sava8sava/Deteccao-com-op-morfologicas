import os 
import cv2
from cv2.gapi import threshold
import numpy as np 
'''
    Mapa de transformações morfologicas:
    E = erosão 
    D = Dilatação 
    O = abertura 
    C = fechamento
    B = Blackhat
'''

class Pipeline: 
    def __init__(self,path_to_images : str): 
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
         
        self.pre = self.pre_process(self.image_list,self.images_path_list)
        if not self.pre:
            return 
        

        self.binary_images = []
        self.binary_images = self.limiarization(self.pre)
        if not self.binary_images:
            return  
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        self.morph_imgs = self.morphology_pipeline(self.binary_images,"oo",kernel)
        if not self.morph_imgs:
            return

        self.filled = [self.fill_holes_robust(img) for img in self.morph_imgs] 
        self.count = self.count_cells(self.filled)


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
        CONTRAST_LIMIT = 1.0
        #CLAHE (Contrast Limited Adaptive Histogram Equalization).
        #calcula o contraste local durante a equalização 
        clahe = cv2.createCLAHE(clipLimit=CONTRAST_LIMIT,tileGridSize=(5,5))
        try:
            for i,image in enumerate(image_list):
                #fullpath = os.path.join(self.pro_path,self.images_path_list[i]) 
                processed_image = clahe.apply(image)
                processed_image =cv2.GaussianBlur(processed_image,(3,3),0)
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
                _,bin_image = cv2.threshold(image,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
                #bin_image = cv2.adaptiveThreshold(image,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,51,7)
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
    
    def fill_holes(self,img):
        h, w  = img.shape

        inv = cv2.bitwise_not(img)

        mask = np.zeros((h+2,w+2),np.uint8)
        flood= inv.copy()
        cv2.floodFill(flood,mask,(0,0),255)
        
        self.visualization([flood])
        flood_inv = cv2.bitwise_not(flood)

        filled = img | flood_inv


        return filled 

    def count_cells(self,imgs,min_area=300):
        cell_counts = []
        try:
            for img in imgs:
                num_labels,labels = cv2.connectedComponents(img)
                aux = 0

                for label in range(1, num_labels):
                    area = np.sum(labels == label)

                    if area >= min_area:
                        aux += 1 
                
                cell_counts.append(aux)

            return cell_counts
        except Exception as e:
            print(f"erro ->{e}")
            return []

      
    def fill_holes_robust(self, img):
        img_copy = img.copy()
        
        if np.mean(img) > 127:  
            img_inv = cv2.bitwise_not(img_copy)
            objects_are_white = False
        else:
            img_inv = img_copy.copy()
            objects_are_white = True
        
        num_labels, labels = cv2.connectedComponents(img_inv)
        
        filled = img_inv.copy()
        
        for label in range(1, num_labels):

            mask = (labels == label).astype(np.uint8) * 255
        
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            mask_filled = np.zeros_like(mask)
            cv2.drawContours(mask_filled, contours, -1, 255, thickness=cv2.FILLED)
            
            holes = cv2.bitwise_and(mask_filled, cv2.bitwise_not(mask))
        
            filled = cv2.bitwise_or(filled, holes)
    
        if not objects_are_white:
            filled = cv2.bitwise_not(filled)
        
        return filled
   
if __name__ == "__main__":
    path = "Imagens/originais"
    data = Pipeline(path)
    print(data.count)
    data.visualization(data.filled)
 
