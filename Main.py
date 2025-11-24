import os 
import cv2
import numpy as np 


class Images: 
    def __init__(self,path_to_images : str,processed_ipath : str):
        
        self.base_path = path_to_images
        self.images_path_list = self.get_image_list(path_to_images)
        if not self.images_path_list:
            return 
        
        self.image_list = [] 
        self.image_list = self.open_images(self.images_path_list)
        if not self.image_list:
            return 
                
        
        self.pro_path = processed_ipath 
        self.processed_images = []
        self.processed_images = self.pre_process(self.image_list)
        if not self.processed_images:
            return 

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

    def get_histograms(self):
        pass 
    
    def pre_process(self,image_list):
        pro_images = []
        CONTRAST_LIMIT = 2.0
        #CLAHE (Contrast Limited Adaptive Histogram Equalization).
        #calcula o contraste local durante a equalização 
        clahe = cv2.createCLAHE(clipLimit=CONTRAST_LIMIT,tileGridSize=(8,8))
        try:
            for i,image in enumerate(image_list):
                #fullpath = os.path.join(self.pro_path,self.images_path_list[i])
                processed_image = clahe.apply(image)

                if processed_image is not None:
                    pro_images.append(image)
                else:
                    print(f"Não foi possivel pre-processar a imagem - {self.images_path_list[i]}")
            
            return pro_images

        except Exception as e:
            print(f"Erro durante o pre-processamento:{e}")


if __name__ == "__main__":
    path = "Imagens/imagens_originais"
    pre_processed_path = "Imagens/processadas"
    data = Images(path,pre_processed_path)
    data.visualization(data.processed_images)
